// slice_by_anchor_line_env.sc
// Joern 4.0.383 — Anchor-line slicer using multi-CWE style:
// - Seed at/near ANCHOR_LINE (or anchors from ANCHORS_FILE) with SEARCH_PAD
// - Backward DDG (ddgIn) + forward "use" emulation
// - Adapts steps by node type (call/identifier/local/expr/ctrl/etc.)
// - Emits a single JSON line per anchor with anchor + slice entries
//
// ENV (env wins over --params):
//   ANCHOR_LINE       (Int; required if ANCHORS_FILE not set)
//   FILE              (String; optional absolute path to source file; used in single-anchor mode)
//   ANCHORS_FILE      (String; optional path to file with lines "FILE:LINE"; batch mode)
//   OUT_FILE          (String; default "slice_output.jsonl")
//   MAX_DEPTH         (Int; default 80)
//   MODE              ("backward"|"forward"|"both"; default "backward")   // forward is emulated
//   ALLOW_CROSS_CALLS (Int; 1/0; default 1)
//   CFG_GUARDS        (Int; 1/0; default 1)   // include guarding conditionals
//   STRUCT_DECLS      (Int; 1/0; default 1)   // add struct member decls for field access
//   INTRA_METHOD_ONLY (Int; 1/0; default 0)   // if 1, don't jump across calls
//   CONTEXT_PAD       (Int; default 1)        // code padding lines if tiny slice
//   MIN_LINES         (Int; default 2)
//   SEARCH_PAD        (Int; default 5)        // snap-to-nearest executable line ±N
//
// Single-anchor usage:
//   export FILE=/abs/path/foo.c
//   export ANCHOR_LINE=123
//   joern cpg.bin --script slice_by_anchor_line_env.sc
//
// Batch usage (preferred for speed):
//   cat > anchors_for_dir.txt <<EOF
//   /abs/path/foo.c:123
//   /abs/path/foo.c:200
//   /abs/path/bar.c:47
//   EOF
//   export ANCHORS_FILE=/path/to/anchors_for_dir.txt
//   export OUT_FILE=/path/to/anchor_slices.jsonl
//   joern cpg.bin --script slice_by_anchor_line_env.sc
//
// Output: appends ONE JSON line per anchor to OUT_FILE, e.g.:
// {"anchor_line_number":123,"anchor_filename":"/abs/path/foo.c","anchor_function_name":"foo","slices":[["/abs/path/foo.c",120,"x = y;"], ...]}

import io.shiftleft.semanticcpg.language.*
import io.joern.dataflowengineoss.language.*     // ddgIn
import io.shiftleft.codepropertygraph.generated.nodes.*
import io.shiftleft.codepropertygraph.generated.Operators
import java.nio.file.{Files, Paths}
import java.util.regex.Pattern
import scala.collection.mutable
import scala.util.Try
import ujson.{Arr, Num, Obj, Str, Null, Value}

// ------------------------- Config --------------------------------------------

case class Args(
  anchorLine: Int,
  file: Option[String] = None,
  anchorsFile: Option[String] = None,
  outFile: String = "slice_output.jsonl",
  mode: String = "backward",           // "backward" | "forward" | "both"
  maxDepth: Int = 80,
  allowCrossCalls: Boolean = true,
  cfgGuards: Boolean = true,
  structDecls: Boolean = true,
  intraMethodOnly: Boolean = false,
  contextPad: Int = 1,
  minLines: Int = 2,
  searchPad: Int = 5
)

def firstNonEmpty(xs: Option[String]*): Option[String] =
  xs.collectFirst { case Some(v) if v.trim.nonEmpty => v.trim }

def getKVParams(): Map[String, String] = {
  val raw = sys.props.get("params").orElse(sys.env.get("JOERN_PARAMS")).getOrElse("")
  raw.split(",").toVector.map(_.trim).filter(_.contains("=")).flatMap { s =>
    val p = s.split("=", 2); if (p.length == 2) Some(p(0).trim -> p(1).trim) else None
  }.toMap
}
def getEnv(k: String): Option[String] = sys.env.get(k).filter(_.nonEmpty)
def getPropOrParam(k: String, kv: Map[String, String]): Option[String] =
  sys.props.get(k).filter(_.nonEmpty).orElse(kv.get(k).filter(_.nonEmpty))
def readInt(key: String, default: => Int, kv: Map[String, String]): Int =
  firstNonEmpty(getEnv(key), getPropOrParam(key, kv)).flatMap(s => Try(s.toInt).toOption).getOrElse(default)
def readStr(key: String, default: => String, kv: Map[String, String]): String =
  firstNonEmpty(getEnv(key), getPropOrParam(key, kv)).getOrElse(default)
def readBool01(key: String, default: => Boolean, kv: Map[String, String]): Boolean = {
  firstNonEmpty(getEnv(key), getPropOrParam(key, kv)) match {
    case Some(s) if s == "1" || s.equalsIgnoreCase("true") || s.equalsIgnoreCase("t") || s.equalsIgnoreCase("yes") || s.equalsIgnoreCase("y") => true
    case Some(s) if s == "0" || s.equalsIgnoreCase("false") || s.equalsIgnoreCase("f") || s.equalsIgnoreCase("no")  || s.equalsIgnoreCase("n") => false
    case _ => default
  }
}

def parseArgs(): Args = {
  val kv = getKVParams()

  val anchorsFileOpt =
    firstNonEmpty(getEnv("ANCHORS_FILE"), getPropOrParam("ANCHORS_FILE", kv))

  val anchorLineOpt =
    firstNonEmpty(getEnv("ANCHOR_LINE"), getPropOrParam("ANCHOR_LINE", kv)).flatMap(s => Try(s.toInt).toOption)

  // If ANCHORS_FILE is set, we don't require ANCHOR_LINE (it won't be used).
  val anchorLine =
    anchorLineOpt
      .orElse(anchorsFileOpt.map(_ => 0)) // dummy value for batch mode
      .getOrElse {
        System.err.println("ERROR: set ANCHOR_LINE (for single-anchor mode) or ANCHORS_FILE (for batch mode).")
        sys.exit(2); 0
      }

  Args(
    anchorLine       = anchorLine,
    file             = firstNonEmpty(getEnv("FILE"), getPropOrParam("FILE", kv)),
    anchorsFile      = anchorsFileOpt,
    outFile          = readStr("OUT_FILE", "slice_output.jsonl", kv),
    mode             = readStr("MODE", "backward", kv).toLowerCase,
    maxDepth         = readInt("MAX_DEPTH", 80, kv),
    allowCrossCalls  = readBool01("ALLOW_CROSS_CALLS", true, kv),
    cfgGuards        = readBool01("CFG_GUARDS", true, kv),
    structDecls      = readBool01("STRUCT_DECLS", true, kv),
    intraMethodOnly  = readBool01("INTRA_METHOD_ONLY", false, kv),
    contextPad       = readInt("CONTEXT_PAD", 1, kv),
    minLines         = readInt("MIN_LINES", 2, kv),
    searchPad        = readInt("SEARCH_PAD", 5, kv)
  )
}

// ------------------------- Basic helpers -------------------------------------

case class SliceEntry(file: String, line: Int, code: String)
def safeStr(s: String): String = if (s == null) "" else s
def loc(n: StoredNode): String = n.location.filename
def ln(n: StoredNode): Int     = n.location.lineNumber.getOrElse(-1)
def codeOf(n: StoredNode): String = n match {
  case e: Expression => Option(e.code).getOrElse("").trim
  case _             => ""
}

// robust file resolve base (exact -> basename regex -> all files)
def baseForFileOpt(fileOpt: Option[String]) = fileOpt match {
  case Some(fn) =>
    val exact = cpg.file.nameExact(fn)
    if (exact.nonEmpty) exact.ast
    else {
      val base = Paths.get(fn).getFileName.toString
      val pat  = ".*" + Pattern.quote(base) + "$"
      val approx = cpg.file.name(pat)
      if (approx.nonEmpty) approx.ast else cpg.file.ast
    }
  case None => cpg.file.ast
}

// snap-to-nearest executable line
def seedsAtOrNear(line: Int, fileOpt: Option[String], searchPad: Int): List[StoredNode] = {
  val base = baseForFileOpt(fileOpt)

  def execAt(l: Int): List[StoredNode] = base.isCfgNode.lineNumber(l).l.collect { case x: StoredNode => x }
  val deltas = (0 to searchPad).flatMap(d => if (d == 0) Seq(0) else Seq(d, -d))

  val hit = deltas.collectFirst { d =>
    val l = line + d
    val xs = execAt(l)
    if (xs.nonEmpty) xs.distinct else null
  }
  if (hit.isDefined && hit.get != null) hit.get
  else {
    val callHit = deltas.collectFirst { d =>
      val l = line + d
      val xs = base.isCall.lineNumber(l).l.collect { case x: StoredNode => x }
      if (xs.nonEmpty) xs.distinct else null
    }
    if (callHit.isDefined && callHit.get != null) callHit.get
    else {
      val idHit = deltas.collectFirst { d =>
        val l = line + d
        val xs = base.isIdentifier.lineNumber(l).l.collect { case x: StoredNode => x }
        if (xs.nonEmpty) xs.distinct else null
      }
      if (idHit.isDefined && idHit.get != null) idHit.get else Nil
    }
  }
}

// ------------------------- Multi-CWE style utilities -------------------------

// state
val seenNodes = mutable.Set.empty[Long]
val seenCalls = mutable.Set.empty[Long]
val accNodes  = mutable.Set.empty[SliceEntry]

def addEntry(n: StoredNode): Unit =
  accNodes += SliceEntry(safeStr(loc(n)), ln(n), safeStr(codeOf(n)))

case class Work(n: StoredNode, depth: Int, dir: String) // dir = "back" or "fwd"
def enqueueAll(q: mutable.Queue[Work], xs: IterableOnce[StoredNode], d: Int, dir: String): Unit =
  xs.iterator.foreach(x => q.enqueue(Work(x, d, dir)))

// enclosing method (by (file,line) containment)
def enclosingMethodOf(n: StoredNode): Option[Method] = {
  val file = loc(n); val line = ln(n)
  if (file == null || file.isEmpty || line < 0) return None
  cpg.method.toList.find { m =>
    val mFile = m.location.filename
    val l1 = m.lineNumber.getOrElse(Int.MinValue)
    val l2 = m.lineNumberEnd.getOrElse(Int.MaxValue)
    mFile == file && l1 <= line && line <= l2
  }
}

// decls for identifiers
def enqueueDecls(id: Identifier, q: mutable.Queue[Work], d: Int, dir: String): Unit = {
  id.refsTo.foreach {
    case l: Local             => enqueueAll(q, List(l), d+1, dir)
    case p: MethodParameterIn => enqueueAll(q, List(p), d+1, dir)
    case m: Member            => enqueueAll(q, List(m), d+1, dir)
    case _ =>
  }
}

// collect identifier names from node
def namesFromNode(n: StoredNode): Set[String] = n match {
  case id: Identifier         => Set(id.name)
  case l: Local               => Set(l.name)
  case p: MethodParameterIn   => Set(p.name)
  case e: Expression          => e.ast.isIdentifier.name.toSet
  case cs: ControlStructure   => cs.condition.ast.isIdentifier.name.toSet
  case _                      => Set.empty[String]
}

// optionally pull guarding conditionals
def maybeEnqueueCfgGuards(n: StoredNode, cfg: Args, q: mutable.Queue[Work], d: Int, dir: String): Unit = {
  if (!cfg.cfgGuards) return
  n match {
    case e: Expression =>
      val ids = e.ast.isIdentifier.name.toSet
      e.cfgIn.collect { case cs: ControlStructure => cs }.foreach { cs =>
        val condIds = cs.condition.ast.isIdentifier.name.toSet
        if (ids.intersect(condIds).nonEmpty) {
          addEntry(cs)
          enqueueAll(q, cs.condition.toList, d+1, dir)
        }
      }
    case _ =>
  }
}

// backward DDG (works on 4.0.383 on CfgNode/Expression)
def followBackward(n: StoredNode): Iterable[StoredNode] = n match {
  case c: CfgNode if c.ddgIn.nonEmpty => c.ddgIn.toList
  case e: Expression                  => e.ddgIn.toList
  case _                              => List.empty
}

// forward "use" emulation: same method/file, later line, same identifiers
def enqueueForwardUses(n: StoredNode, cfg: Args, q: mutable.Queue[Work], d: Int): Unit = {
  val file = loc(n); val line = ln(n)
  enclosingMethodOf(n).foreach { m =>
    val names = namesFromNode(n)
    if (names.nonEmpty) {
      m.ast.isIdentifier.toList
        .filter(id => loc(id) == file && ln(id) > line && names.contains(id.name))
        .foreach { id =>
          addEntry(id)
          enqueueAll(q, List(id), d+1, "fwd")
        }
    }
  }
}

// field access context
def enqueueFieldContext(c: Call, cfg: Args, q: mutable.Queue[Work], d: Int, dir: String): Unit = {
  Try(c.argument(1)).toOption.foreach { base => enqueueAll(q, List(base), d+1, dir) }
  if (cfg.structDecls) {
    val fieldNameOpt = Try(c.argument(2)).toOption.collect { case i: Identifier => i.name }
    fieldNameOpt.foreach { fname =>
      cpg.member.nameExact(fname).take(5).foreach(addEntry)
    }
  }
}

val NUMERIC_OPS = Set(
  Operators.addition, Operators.subtraction, Operators.multiplication,
  Operators.division, Operators.modulo, Operators.shiftLeft,
  Operators.and, Operators.or, Operators.xor, Operators.cast
)
val DEREF_OPS    = Set(Operators.indirection, Operators.addressOf, Operators.pointerShift)
val INDEX_OPS    = Set(Operators.indirectIndexAccess)
def isNumericOpCall(c: Call): Boolean = NUMERIC_OPS.contains(c.name)
def isUsefulProducerCall(c: Call): Boolean =
  isNumericOpCall(c) || c.name == "strlen" || c.name == "wcslen" || c.name == "sizeof"

// ------------------------- BFS core ------------------------------------------

def bfs(cfg: Args, seeds: List[(StoredNode,String)]): Unit = {
  val q = new mutable.Queue[Work]()
  seeds.foreach { case (s, dir) => q.enqueue(Work(s, 1, dir)) }

  while (q.nonEmpty) {
    val w = q.dequeue()
    val n = w.n; val d = w.depth; val dir = w.dir
    if (!seenNodes(n.id) && d <= cfg.maxDepth) {
      seenNodes += n.id
      addEntry(n)
      maybeEnqueueCfgGuards(n, cfg, q, d, dir)

      n match {
        case l: Local =>
          val v = l.name
          cpg.call.name(Operators.assignment)
            .where(_.argument(1).codeExact(v))
            .filterNot(c => seenCalls(c.id))
            .foreach { asn =>
              seenCalls += asn.id; addEntry(asn)
              Option(asn.argument(2)).foreach { arg2 => enqueueAll(q, List(arg2), d+1, dir) }
              if (cfg.mode != "backward") enqueueForwardUses(asn, cfg, q, d+1)
            }

        case p: MethodParameterIn if cfg.allowCrossCalls && !cfg.intraMethodOnly =>
          val callSites =
            if (p.method.callIn.nonEmpty) p.method.callIn.toList
            else cpg.call.name(p.method.name).toList
          callSites.foreach { c =>
            if (!seenCalls(c.id)) { seenCalls += c.id; addEntry(c) }
            enqueueAll(q, c.argument.toList, d+1, dir)
          }

        case id: Identifier =>
          enqueueDecls(id, q, d, dir)
          if (cfg.mode != "backward") enqueueForwardUses(id, cfg, q, d)

        case c: Call if c.name == Operators.fieldAccess =>
          enqueueFieldContext(c, cfg, q, d, dir)

        case c: Call if INDEX_OPS.contains(c.name) || DEREF_OPS.contains(c.name) || isUsefulProducerCall(c) =>
          enqueueAll(q, c.argument.toList, d+1, dir)

        case e: Expression =>
          val raw = Option(e.code).getOrElse("")
          val v = raw.replace("*", "")
          cpg.call.name(Operators.assignment)
            .where(_.argument(1).codeExact(v))
            .filterNot(c => seenCalls(c.id))
            .foreach { asn =>
              seenCalls += asn.id; addEntry(asn)
              Option(asn.argument(2)).foreach { arg2 => enqueueAll(q, List(arg2), d+1, dir) }
              if (cfg.mode != "backward") enqueueForwardUses(asn, cfg, q, d+1)
            }

        case cs: ControlStructure =>
          enqueueAll(q, cs.condition.toList, d+1, dir)

        case _ => ()
      }

      // backward DDG only
      enqueueAll(q, followBackward(n), d+1, dir)
    }
  }
}

// ------------------------- Anchor seeding & output ---------------------------

def makeSeedsForAnchor(cfg: Args, anchor: StoredNode): List[(StoredNode,String)] = anchor match {
  case c: Call =>
    val args = c.argument.toList
    val back = args.map(_ -> "back")
    val fwd  = if (cfg.mode == "both") (c -> "fwd") :: args.map(_ -> "fwd") else Nil
    back ++ fwd

  case id: Identifier =>
    (List(id -> "back") ++ (if (cfg.mode == "both") List(id -> "fwd") else Nil))

  case e: Expression =>
    (List(e -> "back") ++ (if (cfg.mode == "both") List(e -> "fwd") else Nil))

  case cs: ControlStructure =>
    (List(cs -> "back") ++ (if (cfg.mode == "both") List(cs -> "fwd") else Nil))

  case other =>
    List(other -> "back")
}

def padWithContext(file: String, anchorLine: Int, lines: Set[Int], cfg: Args): Seq[Int] = {
  if (lines.size >= cfg.minLines) lines.toSeq.sorted
  else (lines ++ ((anchorLine - cfg.contextPad) to (anchorLine + cfg.contextPad))).toSeq.sorted
}

def writeRecord(outFile: String, anchor: StoredNode, ordered: List[SliceEntry]): Unit = {
  val pw = new java.io.PrintWriter(new java.io.FileOutputStream(outFile, /*append*/ true))
  try {
    val anchorFn = safeStr(loc(anchor))
    val jSlices: Value = Arr.from(
      ordered.map(e => Arr(Str(safeStr(e.file)), Num(e.line.toDouble), Str(safeStr(e.code))))
    )
    val json = Obj(
      "anchor_line_number"   -> Num(ln(anchor).toDouble),
      "anchor_filename"      -> Str(anchorFn),
      "anchor_function_name" -> Str(Option(enclosingMethodOf(anchor).map(_.name).getOrElse("")).getOrElse("")),
      "slices"               -> jSlices
    )
    pw.println(json.render())
  } finally pw.close()
}

// ------------------------- Per-anchor runner ---------------------------------

def runForAnchor(cfg: Args, filePath: String, requestedLine: Int): Unit = {
  val seeds = seedsAtOrNear(requestedLine, Some(filePath), cfg.searchPad)
  if (seeds.isEmpty) {
    System.err.println(s"[slice_by_anchor_line] No seed nodes near line $requestedLine in file $filePath")
    return
  }

  val anchor = seeds.head

  // reset per-anchor state
  seenNodes.clear()
  seenCalls.clear()
  accNodes.clear()

  val seedsForBfs = makeSeedsForAnchor(cfg, anchor)
  bfs(cfg, seedsForBfs)

  // group -> pad -> sort -> append anchor at end for readability
  val grouped = accNodes.groupBy(_.file)
  val withPad = grouped.toList.flatMap { case (f, entries) =>
    val lines = entries.map(_.line).toSet
    val padded = padWithContext(f, requestedLine, lines, cfg)
    // Rebuild entries in the padded order, reusing code from nearest captured lines
    val byLine = entries.groupBy(_.line).view.mapValues(_.head).toMap
    padded.map { ln =>
      byLine.getOrElse(ln, SliceEntry(f, ln, ""))
    }
  }.sortBy(e => (e.file, e.line))

  val anchorEntry = SliceEntry(safeStr(loc(anchor)), ln(anchor), safeStr(codeOf(anchor)))
  val ordered = (withPad.filterNot(e => e.file == anchorEntry.file && e.line == anchorEntry.line) :+ anchorEntry).distinct

  writeRecord(cfg.outFile, anchor, ordered)
  println(s"[+] Wrote slice for $filePath:$requestedLine to ${cfg.outFile} (entries: ${ordered.size})")
}

// ------------------------- Batch runner --------------------------------------

def runFromAnchorsFile(cfg: Args, anchorsPath: String): Unit = {
  val src = scala.io.Source.fromFile(anchorsPath)
  try {
    for (raw <- src.getLines()) {
      val line = raw.trim
      if (line.nonEmpty && !line.startsWith("#")) {
        val parts = line.split(":", 2)
        if (parts.length == 2) {
          val f = parts(0)
          val lnOpt = Try(parts(1).toInt).toOption
          lnOpt match {
            case Some(reqLine) =>
              runForAnchor(cfg, f, reqLine)
            case None =>
              System.err.println(s"[slice_by_anchor_line] Could not parse line number in '$line'")
          }
        } else {
          System.err.println(s"[slice_by_anchor_line] Invalid anchor spec (expected FILE:LINE): '$line'")
        }
      }
    }
  } finally src.close()
}

// ------------------------- Entrypoint ----------------------------------------

val cfg = parseArgs()

cfg.anchorsFile match {
  case Some(path) if path.nonEmpty =>
    // Batch mode: many FILE:LINE anchors in ANCHORS_FILE
    println(s"[slice_by_anchor_line] Batch mode using ANCHORS_FILE=$path  OUT_FILE=${cfg.outFile}")
    runFromAnchorsFile(cfg, path)

  case _ =>
    // Single-anchor mode: use FILE + ANCHOR_LINE
    val filePath = cfg.file.getOrElse {
      System.err.println("ERROR: FILE must be set for single-anchor mode (when ANCHORS_FILE is not used).")
      sys.exit(2); ""
    }
    println(s"[slice_by_anchor_line] Single-anchor mode for $filePath:${cfg.anchorLine}  OUT_FILE=${cfg.outFile}")
    runForAnchor(cfg, filePath, cfg.anchorLine)
}
