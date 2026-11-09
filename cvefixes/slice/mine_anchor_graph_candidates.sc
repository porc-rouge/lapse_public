import io.shiftleft.semanticcpg.language.*
import io.joern.dataflowengineoss.language.*
import io.shiftleft.codepropertygraph.generated.nodes.*
import scala.collection.mutable
import scala.util.Try
import java.nio.file.{Files, Paths}
import java.io.PrintWriter
import java.util.regex.Pattern
import ujson.*

def env(name: String, default: String = ""): String = sys.env.getOrElse(name, default)

val anchorsFile = env("ANCHORS_FILE")
val outFile = env("OUT_FILE")
val searchPad = Try(env("SEARCH_PAD", "2").toInt).getOrElse(2)
val cfgSteps = Try(env("CFG_STEPS", "2").toInt).getOrElse(2)

if (anchorsFile.isEmpty || outFile.isEmpty) {
  throw new RuntimeException("ANCHORS_FILE and OUT_FILE must be set")
}

case class AnchorSeed(file: String, line: Int)

def parseAnchor(raw: String): Option[AnchorSeed] = {
  val line = raw.trim
  if (line.isEmpty) None
  else {
    val idx = line.lastIndexOf(':')
    if (idx < 0) None
    else {
      val file = line.substring(0, idx)
      val ln = Try(line.substring(idx + 1).toInt).getOrElse(-1)
      if (file.nonEmpty && ln > 0) Some(AnchorSeed(file, ln)) else None
    }
  }
}

val anchors: List[AnchorSeed] =
  Files.readAllLines(Paths.get(anchorsFile)).toArray.toList
    .collect { case x: String => x }
    .flatMap(parseAnchor)

def locFile(n: StoredNode): String =
  Option(n.location).flatMap(x => Option(x.filename)).getOrElse("")

def locLine(n: StoredNode): Int =
  Option(n.location).flatMap(x => x.lineNumber).getOrElse(-1)

def codeOf(n: StoredNode): String = n match {
  case e: Expression => Option(e.code).getOrElse("").replace('\n', ' ').trim
  case _             => ""
}

def canonicalFileName(name: String): String = {
  val p = Paths.get(name).normalize()
  val rooted = if (p.isAbsolute) p else Paths.get(sys.env.getOrElse("SOURCE_ROOT", ".")).resolve(p)
  rooted.toAbsolutePath.normalize().toString
}
def baseForFile(file: String) =
  cpg.file.filter(f => canonicalFileName(f.name) == canonicalFileName(file)).ast

def seedsAtOrNear(line: Int, file: String, pad: Int): List[StoredNode] = {
  val deltas = (0 to pad).flatMap(d => if (d == 0) Seq(0) else Seq(d, -d))
  def atLine(l: Int): List[StoredNode] = {
    val nodes = baseForFile(file).isCfgNode.lineNumber(l).l.collect { case n: StoredNode => n }
    if (nodes.nonEmpty) nodes.distinct.sortBy(_.id)
    else baseForFile(file).isCall.lineNumber(l).l.collect { case n: StoredNode => n }.distinct.sortBy(_.id)
  }
  deltas.iterator.map(d => atLine(line + d)).find(_.nonEmpty).getOrElse(Nil)
}

def cfgPrevNodes(n: StoredNode): List[StoredNode] = n match {
  case c: CfgNode => Try(c.cfgPrev.l).getOrElse(Nil).collect { case x: StoredNode => x }
  case _          => Nil
}

def cfgNextNodes(n: StoredNode): List[StoredNode] = n match {
  case c: CfgNode => Try(c.cfgNext.l).getOrElse(Nil).collect { case x: StoredNode => x }
  case _          => Nil
}

def ddgInNodes(n: StoredNode): List[StoredNode] = n match {
  case c: CfgNode    => Try(c.ddgIn.l).getOrElse(Nil).collect { case x: StoredNode => x }
  case e: Expression => Try(e.ddgIn.l).getOrElse(Nil).collect { case x: StoredNode => x }
  case _             => Nil
}

def stepMany(start: List[StoredNode], steps: Int, fn: StoredNode => List[StoredNode]): List[StoredNode] = {
  val seen = mutable.LinkedHashMap.empty[Long, StoredNode]
  var frontier = start
  var depth = 0
  while (depth < steps && frontier.nonEmpty) {
    val next = frontier.flatMap(fn).filter { n =>
      val id = n.id
      !seen.contains(id)
    }
    next.foreach(n => seen.update(n.id, n))
    frontier = next
    depth += 1
  }
  seen.values.toList
}

def sameFile(file: String)(n: StoredNode): Boolean = {
  val loc = locFile(n)
  loc.nonEmpty && canonicalFileName(loc) == canonicalFileName(file)
}

def uniqueSortedLines(nodes: List[StoredNode]): List[Int] =
  nodes.map(locLine).filter(_ > 0).distinct.sorted

val writer = new PrintWriter(outFile)
try {
  anchors.foreach { anchor =>
    val seeds = seedsAtOrNear(anchor.line, anchor.file, searchPad).filter(sameFile(anchor.file))
    val prev = stepMany(seeds, cfgSteps, cfgPrevNodes).filter(sameFile(anchor.file))
    val next = stepMany(seeds, cfgSteps, cfgNextNodes).filter(sameFile(anchor.file))
    val ddg = (seeds ++ prev ++ next).flatMap(ddgInNodes).filter(sameFile(anchor.file))
    val neighborhood = (seeds ++ prev ++ next ++ ddg)
      .groupBy(_.id)
      .values
      .map(_.head)
      .toList
      .filter(sameFile(anchor.file))

    val calls = neighborhood.collect { case c: Call => c }
      .groupBy(c => (locLine(c), c.name))
      .values
      .map(_.head)
      .toList
      .sortBy(c => (locLine(c), c.name))

    val controlLines = uniqueSortedLines(neighborhood.collect { case c: ControlStructure => c })
    val payload = Obj(
      "anchor_file" -> Str(anchor.file),
      "anchor_line" -> Num(anchor.line),
      "seed_lines" -> Arr.from(uniqueSortedLines(seeds).map(Num(_))),
      "cfg_prev_lines" -> Arr.from(uniqueSortedLines(prev).map(Num(_))),
      "cfg_next_lines" -> Arr.from(uniqueSortedLines(next).map(Num(_))),
      "ddg_in_lines" -> Arr.from(uniqueSortedLines(ddg).map(Num(_))),
      "control_lines" -> Arr.from(controlLines.map(Num(_))),
      "candidate_lines" -> Arr.from(uniqueSortedLines(neighborhood).map(Num(_))),
      "calls" -> Arr.from(
        calls.map { c =>
          Obj(
            "line" -> Num(locLine(c)),
            "name" -> Str(Option(c.name).getOrElse("")),
            "code" -> Str(codeOf(c)),
            "args" -> Arr.from(Try(c.argument.l).getOrElse(Nil).map(arg => Str(codeOf(arg))))
          )
        }
      )
    )
    writer.println(payload.render())
  }
} finally {
  writer.close()
}
