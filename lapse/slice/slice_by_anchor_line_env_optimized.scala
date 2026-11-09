// slice_by_anchor_line_env_pq_sink.sc
// Joern 4.0.383 — Anchor-line slicer tuned for real-world C/C++ (e.g., CVEFixes)
// + Priority-queue “best-first” expansion
// + Sink-neighborhood expansion (explicitly pulls defs/guards around sensitive ops)
//
// ----------------------------------------------------------------------------
// Why this exists
// ----------------------------------------------------------------------------
// Juliet is small, local, and patternized; many simplistic slicers work well there.
// CVEFixes is real-world: reused variable names, wrappers, deeper call chains,
// more struct/field use, multi-line expressions, and scattered validation logic.
//
// This script keeps original "anchor-line slicing" workflow, but makes the
// slice both (a) less noisy and (b) more likely to include the causal context
// around memory-safety sinks.
//
// ----------------------------------------------------------------------------
// Key improvements vs the original script
// ----------------------------------------------------------------------------
// 1) SYMBOL-PRECISE DEF/USE EXPANSION (less noise)
//    - Removes global “codeExact(variableName)” assignment scans.
//    - Uses identifier.refsTo(...) and LHS refsTo(...) matching to find defs.
//
// 2) FORWARD CONTROL/FLOW CONTEXT
//    - Uses CFG successors in forward mode and ddgIn in backward mode.
//    - Keeps a conservative forward-use fallback (refsTo-based, same method).
//
// 3) TIGHTER INTER-PROCEDURAL EXPANSION
//    - call -> callee (bounded): seed callee params by argument order (forward).
//    - param -> callers (bounded): map formal param order -> actual arg only (backward).
//    - Hard limits: MAX_CALL_DEPTH, MAX_CALL_SITES, MAX_CALLEES.
//
// 4) BETTER SEEDING
//    - Probes node source lines within the configured nearest-line radius.
//    - Uses up to MAX_SEEDS seed nodes per anchor.
//
// 5) DETERMINISTIC OUTPUT
//    - Emits actual source line text (cached) when possible.
//    - Falls back to “best” node.code hint for that line if file isn’t readable.
//    - Avoids nondeterministic “groupBy(...).head” loss.
//
// 6) PRIORITY QUEUE “BEST-FIRST” EXPANSION (budget-aware semantics focus)
//    - Instead of FIFO BFS, uses PriorityQueue to expand “more vulnerability-likely”
//      nodes first (see below).
//
// 7) SINK-NEIGHBORHOOD EXPANSION (CVEFixes-friendly)
//    - When visiting a sensitive sink-like call/op (memcpy/free/indexing/etc),
//      explicitly enqueues its argument identifiers, their referenced decls,
//      and aggressively pulls in guards and DDG neighbors with extra priority.
//    - This biases the slice to include the size/index/ptr provenance and checks
//      that CVE fixes typically modify.
//
// ----------------------------------------------------------------------------
// What "more vulnerability-likely" means (Priority Queue documentation)
// ----------------------------------------------------------------------------
// Each queued Work item has an integer priority score computed by scoreNode(...).
// The PriorityQueue always expands higher-scoring items first (ties favor
// shallower depth and smaller callDepth).
//
// The score is a cheap, local heuristic proxy for "how likely this node lies on
// a vulnerability-causing/mitigating path" in C/C++.
//
// Score components (additive; tunable via env vars):
//
// A) Sensitive / risky function calls (high signal):
//    - Calls whose name is in built-in sets (MEMCPY_LIKE, IO_LIKE, ALLOC_LIKE, FREE_LIKE)
//      or in user-provided SENSITIVE_APIS / SENSITIVE_APIS_FILE.
//    => +SCORE_SENSITIVE_CALL
//
// B) Pointer/array/index/field operations (damage sites):
//    - <operator>.indirection, <operator>.addressOf, <operator>.pointerShift,
//      <operator>.indirectIndexAccess, <operator>.fieldAccess
//    => +SCORE_PTR_OP
//
// C) Arithmetic/casts (size/index math; overflow boundary):
//    - +, -, *, /, %, shifts, bitwise ops, cast
//    => +SCORE_ARITH
//
// D) Comparisons/logical ops (guards & bounds checks):
//    - <, <=, >, >=, ==, !=, &&, ||, !
//    => +SCORE_COMPARE
//
// E) Assignments (producers):
//    => +SCORE_ASSIGN
//
// F) Control structures (guards; fix sites):
//    => +SCORE_CTRL
//
// G) Return statements (error handling / early exits):
//    => +SCORE_RETURN
//
// H) Call boundary relevance (params often carry tainted sizes/ptrs):
//    => +SCORE_CALL_BOUNDARY (for MethodParameterIn)
//
// I) Pointer-typed locals/params/members (memory safety related):
//    => +SCORE_PTR_VAR
//
// J) Anchor proximity (same file, close to requested anchor line):
//    => +SCORE_ANCHOR_NEAR_HI / +SCORE_ANCHOR_NEAR_LO
//
// K) Near-sink propagation (local neighborhood bias):
//    If a node is enqueued from a high-scoring parent (>= NEAR_SINK_THRESHOLD),
//    it gets an extra +NEAR_SINK_BONUS.
//
// L) Sink-neighborhood boost (explicit neighborhood pull):
//    When visiting a sink-like call/op, we enqueue its neighborhood with an extra
//    +SINK_NEIGHBORHOOD_BOOST (in addition to K). This makes argument provenance,
//    guards, and DDG neighbors rise to the top of the queue under a fixed budget.
//
// ----------------------------------------------------------------------------
// ENV (env wins over --params):
// ----------------------------------------------------------------------------
// Anchor selection / IO:
//   ANCHOR_LINE          (Int; required if ANCHORS_FILE not set)
//   FILE                 (String; absolute path to source file; single-anchor mode)
//   ANCHORS_FILE         (String; file with lines "FILE:LINE"; batch mode)
//   OUT_FILE             (String; default "slice_output.jsonl")
//
// Slice budgets:
//   MODE                 ("backward"|"forward"|"both"; default "backward")
//   MAX_DEPTH            (Int; default 80)      // graph-step depth budget
//   MAX_NODES            (Int; default 450)     // node-visit budget (dir-aware)
//   MAX_SEEDS            (Int; default 5)
//   SEARCH_PAD           (Int; default 5)
//   MIN_LINES            (Int; default 2)
//   CONTEXT_PAD          (Int; default 1)
//
// Cross-procedural limits:
//   ALLOW_CROSS_CALLS    (Int; 1/0; default 1)
//   INTRA_METHOD_ONLY    (Int; 1/0; default 0)
//   MAX_CALL_DEPTH       (Int; default 2)
//   MAX_CALL_SITES       (Int; default 10)
//   MAX_CALLEES          (Int; default 2)
//
// Guard / context toggles:
//   CFG_GUARDS           (Int; 1/0; default 1)
//   MAX_GUARDS           (Int; default 3)
//   CFG_NEIGHBORS        (Int; 1/0; default 1)
//   CFG_STEPS            (Int; default 1)
//   STRUCT_DECLS         (Int; 1/0; default 1)
//   USE_LINE_TEXT        (Int; 1/0; default 1)
//
// Sensitive API lists (optional; adds project-specific wrappers):
//   SENSITIVE_APIS_FILE  (String; file with names; one per line or comma-separated)
//   SENSITIVE_APIS       (String; comma/space-separated names)
//
// Sink-neighborhood expansion (recommended ON for CVEFixes):
//   SINK_NEIGHBORHOOD        (Int; 1/0; default 1)
//   SINK_NEIGHBORHOOD_BOOST  (Int; default 5)
//   SINK_MAX_ARG_IDS         (Int; default 60)   // cap identifiers pulled from call args AST
//   SINK_MAX_DECLS           (Int; default 60)   // cap decls pulled from those identifiers
//
// Scoring knobs (optional):
//   SCORE_SENSITIVE_CALL (Int; default 12)
//   SCORE_PTR_OP         (Int; default 10)
//   SCORE_ARITH          (Int; default 5)
//   SCORE_COMPARE        (Int; default 4)
//   SCORE_ASSIGN         (Int; default 3)
//   SCORE_CTRL           (Int; default 4)
//   SCORE_RETURN         (Int; default 3)
//   SCORE_CALL_BOUNDARY  (Int; default 4)
//   SCORE_PTR_VAR        (Int; default 2)
//   NEAR_SINK_THRESHOLD  (Int; default 12)
//   NEAR_SINK_BONUS      (Int; default 3)
//
//   ANCHOR_NEAR_HI_WIN   (Int; default 10)
//   ANCHOR_NEAR_LO_WIN   (Int; default 30)
//   SCORE_ANCHOR_NEAR_HI (Int; default 2)
//   SCORE_ANCHOR_NEAR_LO (Int; default 1)
//
// Output: appends ONE JSON line per anchor to OUT_FILE.
// Example record:
// {"anchor_line_number":123,"anchor_filename":"/abs/path/foo.c","anchor_function_name":"foo","slices":[["/abs/path/foo.c",120,"x = y;"], ...]}

import io.shiftleft.semanticcpg.language.*
import io.joern.dataflowengineoss.language.*     // ddgIn/ddgOut
import io.shiftleft.codepropertygraph.generated.nodes.*
import io.shiftleft.codepropertygraph.generated.Operators
import java.nio.file.{Files, Paths}
import java.util.regex.Pattern
import scala.collection.mutable
import scala.util.Try
import ujson.{Arr, Num, Obj, Str, Value}

// ------------------------- Config --------------------------------------------

case class Args(
  anchorLine: Int,
  file: Option[String] = None,
  anchorsFile: Option[String] = None,
  outFile: String = "slice_output.jsonl",

  mode: String = "backward",           // "backward" | "forward" | "both"
  maxDepth: Int = 80,
  maxNodes: Int = 450,

  maxCallDepth: Int = 2,
  maxCallSites: Int = 10,
  maxCallees: Int = 2,
  maxSeeds: Int = 5,
  maxGuards: Int = 3,

  allowCrossCalls: Boolean = true,
  intraMethodOnly: Boolean = false,

  cfgGuards: Boolean = true,
  cfgNeighbors: Boolean = true,
  cfgSteps: Int = 1,

  structDecls: Boolean = true,
  useLineText: Boolean = true,

  contextPad: Int = 1,
  minLines: Int = 2,
  searchPad: Int = 5,

  sensitiveApis: Set[String] = Set.empty,

  // Sink-neighborhood expansion
  sinkNeighborhood: Boolean = true,
  sinkNeighborhoodBoost: Int = 5,
  sinkMaxArgIds: Int = 60,
  sinkMaxDecls: Int = 60,

  // scoring knobs
  scoreSensitiveCall: Int = 12,
  scorePtrOp: Int = 10,
  scoreArith: Int = 5,
  scoreCompare: Int = 4,
  scoreAssign: Int = 3,
  scoreCtrl: Int = 4,
  scoreReturn: Int = 3,
  scoreCallBoundary: Int = 4,
  scorePtrVar: Int = 2,
  nearSinkThreshold: Int = 12,
  nearSinkBonus: Int = 3,

  anchorNearHiWin: Int = 10,
  anchorNearLoWin: Int = 30,
  scoreAnchorNearHi: Int = 2,
  scoreAnchorNearLo: Int = 1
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

def parseCsvNames(s: String): Set[String] =
  s.split("[,\\s]+").map(_.trim).filter(_.nonEmpty).toSet

def loadSensitiveApis(path: String): Set[String] = {
  try {
    val src = scala.io.Source.fromFile(path)
    try {
      src.getLines().flatMap { raw =>
        val line = raw.trim
        if (line.isEmpty || line.startsWith("#")) Nil
        else line.split("[,\\s]+").map(_.trim).filter(_.nonEmpty).toList
      }.toSet
    } finally src.close()
  } catch { case error: Exception => throw new IllegalArgumentException(s"Cannot read sensitive API file: $path", error) }
}

def parseArgs(): Args = {
  val kv = getKVParams()

  val anchorsFileOpt =
    firstNonEmpty(getEnv("ANCHORS_FILE"), getPropOrParam("ANCHORS_FILE", kv))

  val anchorLineOpt =
    firstNonEmpty(getEnv("ANCHOR_LINE"), getPropOrParam("ANCHOR_LINE", kv)).flatMap(s => Try(s.toInt).toOption)

  val anchorLine =
    anchorLineOpt
      .orElse(anchorsFileOpt.map(_ => 0)) // dummy in batch mode
      .getOrElse {
        System.err.println("ERROR: set ANCHOR_LINE (single-anchor) or ANCHORS_FILE (batch).")
        sys.exit(2); 0
      }

  val sensFileOpt = firstNonEmpty(getEnv("SENSITIVE_APIS_FILE"), getPropOrParam("SENSITIVE_APIS_FILE", kv))
  val sensInline  = firstNonEmpty(getEnv("SENSITIVE_APIS"),      getPropOrParam("SENSITIVE_APIS", kv))

  val sensFromFile   = sensFileOpt.map(loadSensitiveApis).getOrElse(Set.empty)
  val sensFromInline = sensInline.map(parseCsvNames).getOrElse(Set.empty)

  Args(
    anchorLine       = anchorLine,
    file             = firstNonEmpty(getEnv("FILE"), getPropOrParam("FILE", kv)),
    anchorsFile      = anchorsFileOpt,
    outFile          = readStr("OUT_FILE", "slice_output.jsonl", kv),

    mode             = readStr("MODE", "backward", kv).toLowerCase,
    maxDepth         = readInt("MAX_DEPTH", 80, kv),
    maxNodes         = readInt("MAX_NODES", 450, kv),

    maxCallDepth     = readInt("MAX_CALL_DEPTH", 2, kv),
    maxCallSites     = readInt("MAX_CALL_SITES", 10, kv),
    maxCallees       = readInt("MAX_CALLEES", 2, kv),
    maxSeeds         = readInt("MAX_SEEDS", 5, kv),
    maxGuards        = readInt("MAX_GUARDS", 3, kv),

    allowCrossCalls  = readBool01("ALLOW_CROSS_CALLS", true, kv),
    intraMethodOnly  = readBool01("INTRA_METHOD_ONLY", false, kv),

    cfgGuards        = readBool01("CFG_GUARDS", true, kv),
    cfgNeighbors     = readBool01("CFG_NEIGHBORS", true, kv),
    cfgSteps         = readInt("CFG_STEPS", 1, kv),

    structDecls      = readBool01("STRUCT_DECLS", true, kv),
    useLineText      = readBool01("USE_LINE_TEXT", true, kv),

    contextPad       = readInt("CONTEXT_PAD", 1, kv),
    minLines         = readInt("MIN_LINES", 2, kv),
    searchPad        = readInt("SEARCH_PAD", 5, kv),

    sensitiveApis    = sensFromFile ++ sensFromInline,

    sinkNeighborhood      = readBool01("SINK_NEIGHBORHOOD", true, kv),
    sinkNeighborhoodBoost = readInt("SINK_NEIGHBORHOOD_BOOST", 5, kv),
    sinkMaxArgIds         = readInt("SINK_MAX_ARG_IDS", 60, kv),
    sinkMaxDecls          = readInt("SINK_MAX_DECLS", 60, kv),

    scoreSensitiveCall = readInt("SCORE_SENSITIVE_CALL", 12, kv),
    scorePtrOp         = readInt("SCORE_PTR_OP", 10, kv),
    scoreArith         = readInt("SCORE_ARITH", 5, kv),
    scoreCompare       = readInt("SCORE_COMPARE", 4, kv),
    scoreAssign        = readInt("SCORE_ASSIGN", 3, kv),
    scoreCtrl          = readInt("SCORE_CTRL", 4, kv),
    scoreReturn        = readInt("SCORE_RETURN", 3, kv),
    scoreCallBoundary  = readInt("SCORE_CALL_BOUNDARY", 4, kv),
    scorePtrVar        = readInt("SCORE_PTR_VAR", 2, kv),
    nearSinkThreshold  = readInt("NEAR_SINK_THRESHOLD", 12, kv),
    nearSinkBonus      = readInt("NEAR_SINK_BONUS", 3, kv),

    anchorNearHiWin    = readInt("ANCHOR_NEAR_HI_WIN", 10, kv),
    anchorNearLoWin    = readInt("ANCHOR_NEAR_LO_WIN", 30, kv),
    scoreAnchorNearHi  = readInt("SCORE_ANCHOR_NEAR_HI", 2, kv),
    scoreAnchorNearLo  = readInt("SCORE_ANCHOR_NEAR_LO", 1, kv)
  )
}

// ------------------------- Basic helpers -------------------------------------

case class SliceEntry(file: String, line: Int, code: String)
def safeStr(s: String): String = if (s == null) "" else s

def loc(n: StoredNode): String = safeStr(n.location.filename)
def ln(n: StoredNode): Int     = n.location.lineNumber.getOrElse(-1)
// Some Joern builds expose only lineNumber on generic LocationInfo.
def lnEnd(n: StoredNode): Int  = ln(n)

def containsLine(n: StoredNode, l: Int): Boolean = {
  val s = ln(n)
  if (s < 0) return false
  val e = lnEnd(n)
  val end = if (e < 0) s else e
  s <= l && l <= end
}

// Resolve source identities within the project passed by the Python runner.
// No basename/all-files fallback: an unresolved file must not seed another file.
def canonicalFileName(name: String): String = {
  val p = Paths.get(name).normalize()
  val rooted = if (p.isAbsolute) p else Paths.get(sys.env.getOrElse("SOURCE_ROOT", ".")).resolve(p)
  rooted.toAbsolutePath.normalize().toString
}
def baseForFileOpt(fileOpt: Option[String]) = fileOpt match {
  case Some(fn) => cpg.file.filter(f => canonicalFileName(f.name) == canonicalFileName(fn)).ast
  case None => cpg.file.filter(_ => false).ast
}

// ------------------------- Source line cache + node.code hints ---------------

val fileCache = mutable.Map.empty[String, Array[String]]
val codeHint  = mutable.Map.empty[(String, Int), String] // fallback code per (file,line), keep "best"

def getLineText(file: String, line: Int): String = {
  if (file == null || file.isEmpty || line <= 0) return ""
  val arr = fileCache.getOrElseUpdate(file, {
    try {
      val p = Paths.get(canonicalFileName(file))
      if (!Files.exists(p)) Array.empty[String]
      else {
        val lines = Files.readAllLines(p)
        val out = new Array[String](lines.size())
        var i = 0
        while (i < lines.size()) { out(i) = lines.get(i); i += 1 }
        out
      }
    } catch { case _: Throwable => Array.empty[String] }
  })
  if (line - 1 < arr.length) arr(line - 1) else ""
}

def nodeFallbackCode(n: StoredNode): String = n match {
  case e: Expression => safeStr(Option(e.code).getOrElse("")).trim
  case _             => ""
}

// ------------------------- Seeding: snap to nearest executable line -----------

def seedsAtOrNear(line: Int, fileOpt: Option[String], searchPad: Int, maxSeeds: Int): List[StoredNode] = {
  val deltas = (0 to searchPad).flatMap(d => if (d == 0) Seq(0) else Seq(d, -d))
  // Joern traversals are iterators: obtain a fresh traversal for every probe.
  def atLine(l: Int): List[StoredNode] = {
    val cfgNodes = baseForFileOpt(fileOpt).isCfgNode.l.collect { case x: StoredNode if containsLine(x, l) => x }
    if (cfgNodes.nonEmpty) cfgNodes.distinct.sortBy(_.id)
    else {
      val calls = baseForFileOpt(fileOpt).isCall.l.collect { case x: StoredNode if containsLine(x, l) => x }
      if (calls.nonEmpty) calls.distinct.sortBy(_.id)
      else baseForFileOpt(fileOpt).isIdentifier.l.collect { case x: StoredNode if containsLine(x, l) => x }.distinct.sortBy(_.id)
    }
  }
  deltas.iterator.map(d => atLine(line + d)).find(_.nonEmpty).getOrElse(Nil).take(maxSeeds)
}

// ------------------------- State ---------------------------------------------

// direction-aware seen set: allow exploring same node in back & fwd directions
val seenNodesDir = mutable.Set.empty[(Long, String)] // (id, dir)
val seenCalls    = mutable.Set.empty[Long]
val accLines     = mutable.Set.empty[(String, Int)]

// Avoid enqueuing duplicate nodes:
// store best queued score for (node,dir,callDepth)
val bestQueuedScore = mutable.Map.empty[(Long, String, Int), Int]

// ------------------------- Add entry -----------------------------------------

def addEntry(n: StoredNode, cfg: Args): Unit = {
  val f = loc(n); val l = ln(n)
  if (f.nonEmpty && l > 0) {
    accLines += (f -> l)
    val hint = nodeFallbackCode(n)
    if (hint.nonEmpty) {
      val k = (f, l)
      val prev = codeHint.getOrElse(k, "")
      if (hint.length > prev.length) codeHint(k) = hint
    }
  }
}

// ------------------------- Semantic helpers ----------------------------------

def enclosingMethodOf(n: StoredNode): Option[Method] = {
  // Compatibility path: avoid node.method on generic StoredNode.
  val f = loc(n); val l = ln(n)
  if (f.isEmpty || l < 0) None
  else {
    cpg.method.toList.find { m =>
      val mf = safeStr(m.location.filename)
      val s = m.lineNumber.getOrElse(Int.MinValue)
      val e = m.lineNumberEnd.getOrElse(Int.MaxValue)
      mf == f && s <= l && l <= e
    }
  }
}

def declIdsInAst(n: StoredNode): Set[Long] = {
  val ids: List[Identifier] = n match {
    case e: Expression       => Try(e.ast.isIdentifier.l).getOrElse(Nil)
    case cs: ControlStructure => Try(cs.ast.isIdentifier.l).getOrElse(Nil)
    case c: Call             => Try(c.ast.isIdentifier.l).getOrElse(Nil)
    case _                   => Nil
  }
  ids.flatMap { id =>
    Try(id.refsTo.l.map(_.id)).getOrElse(Nil)
  }.toSet
}

def declIdsInCond(cs: ControlStructure): Set[Long] = {
  Try(
    cs.condition.ast.isIdentifier.l.flatMap { id =>
      Try(id.refsTo.l.map(_.id)).getOrElse(Nil)
    }.toSet
  ).getOrElse(Set.empty[Long])
}

// ------------------------- Def/Use expansion (symbol-precise) ----------------

// Find assignments that define a specific Local within its method (symbol-based)
def assignmentDefsForLocal(l: Local): List[Call] = {
  val calls = Try(Option(l.method)).toOption.flatten match {
    case Some(m) => m.ast.isCall.nameExact(Operators.assignment).l
    case None    => cpg.call.nameExact(Operators.assignment).l
  }
  calls.filter { asn =>
    Try(
      asn.argument(1).ast.isIdentifier.l.exists { id =>
        Try(id.refsTo.l.exists(_.id == l.id)).getOrElse(false)
      }
    ).getOrElse(false)
  }.distinct
}

// Find assignments that define a specific Parameter within its method (symbol-based)
def assignmentDefsForParam(p: MethodParameterIn): List[Call] = {
  val calls = Try(Option(p.method)).toOption.flatten match {
    case Some(m) => m.ast.isCall.nameExact(Operators.assignment).l
    case None    => cpg.call.nameExact(Operators.assignment).l
  }
  calls.filter { asn =>
    Try(
      asn.argument(1).ast.isIdentifier.l.exists { id =>
        Try(id.refsTo.l.exists(_.id == p.id)).getOrElse(false)
      }
    ).getOrElse(false)
  }.distinct
}

// Forward-use fallback: identifiers referencing same decl after a given line in the same method
def forwardUsesForDecl(decl: StoredNode, inMethod: Method, afterLine: Int, limit: Int): List[Identifier] = {
  inMethod.ast.isIdentifier
    .l
    .filter(id => Try(id.refsTo.l.exists(_.id == decl.id)).getOrElse(false))
    .filter(id => ln(id) > afterLine)
    .sortBy(ln)
    .take(limit)
}

// ------------------------- Inter-procedural helpers --------------------------

def isExternalMethod(m: Method): Boolean =
  Try(m.isExternal).getOrElse(false)

def resolveCallees(c: Call): List[Method] = {
  val direct = Try(c.callee.l).getOrElse(Nil)
  if (direct.nonEmpty) return direct

  val mf = Try(c.methodFullName).toOption.getOrElse("")
  if (mf != null && mf.nonEmpty && mf != "<unknown>" && !mf.startsWith("<operator>")) {
    val byFullName = cpg.method.fullNameExact(mf).l
    if (byFullName.nonEmpty) return byFullName
  }

  val nm = Try(c.name).toOption.getOrElse("")
  if (nm != null && nm.nonEmpty && !nm.startsWith("<operator>")) cpg.method.nameExact(nm).l.take(2)
  else Nil
}

// ------------------------- Directional graph expansion -----------------------

def followBackward(n: StoredNode): List[StoredNode] = n match {
  case c: CfgNode     => Try(c.ddgIn.l).getOrElse(Nil)
  case e: Expression  => Try(e.ddgIn.l).getOrElse(Nil)
  case _              => Nil
}

def followForward(n: StoredNode): List[StoredNode] = n match {
  // Some Joern builds do not expose ddgOut on node types; use CFG-next fallback.
  case c: CfgNode     => Try(c.cfgNext.l).getOrElse(Nil)
  case _              => Nil
}

def cfgPrevNodes(n: StoredNode): List[StoredNode] = n match {
  case c: CfgNode => Try(c.cfgPrev.l).getOrElse(Nil)
  case _          => Nil
}
def cfgNextNodes(n: StoredNode): List[StoredNode] = n match {
  case c: CfgNode => Try(c.cfgNext.l).getOrElse(Nil)
  case _          => Nil
}

// ------------------------- C/C++ focused heuristics (sinks / ops) ------------

// Conservative built-in sensitive buckets
val MEMCPY_LIKE = Set("memcpy","memmove","memset","bcopy","strcpy","strncpy","strcat","strncat","sprintf","snprintf","vsnprintf")
val IO_LIKE     = Set("read","recv","recvfrom","fread","gets","getline","getdelim")
val FREE_LIKE   = Set("free","kfree","_free","g_free","CFRelease")
val ALLOC_LIKE  = Set("malloc","calloc","realloc","kmalloc","kzalloc","vmalloc","new","new[]")

val NUMERIC_OPS = Set(
  Operators.addition, Operators.subtraction, Operators.multiplication,
  Operators.division, Operators.modulo, Operators.shiftLeft,
  Operators.and, Operators.or, Operators.xor, Operators.cast
)

val CMP_OPS = Set(
  Operators.lessThan, Operators.lessEqualsThan,
  Operators.greaterThan, Operators.greaterEqualsThan,
  Operators.equals, Operators.notEquals,
  Operators.logicalAnd, Operators.logicalOr, Operators.logicalNot
)

def isSensitiveCallName(name: String, cfg: Args): Boolean = {
  val nm = safeStr(name)
  MEMCPY_LIKE.contains(nm) || IO_LIKE.contains(nm) || FREE_LIKE.contains(nm) || ALLOC_LIKE.contains(nm) || cfg.sensitiveApis.contains(nm)
}

def isPtrOpCall(c: Call): Boolean = {
  val nm = safeStr(c.name)
  nm == Operators.indirection ||
  nm == Operators.addressOf ||
  nm == Operators.pointerShift ||
  nm == Operators.indirectIndexAccess ||
  nm == Operators.fieldAccess
}

def isPointerLikeType(t: String): Boolean = {
  val tt = safeStr(t)
  tt.contains("*") || tt.contains("[]")
}

def typeFullNameOf(n: StoredNode): String = n match {
  case l: Local              => safeStr(Option(l.typeFullName).getOrElse(""))
  case p: MethodParameterIn  => safeStr(Option(p.typeFullName).getOrElse(""))
  case m: Member             => safeStr(Option(m.typeFullName).getOrElse(""))
  case id: Identifier =>
    Try(id.refsTo.l.headOption.map(typeFullNameOf).getOrElse("")).getOrElse("")
  case _                     => ""
}

def stripPtr(t: String): String =
  safeStr(t).replaceAll("\\s*\\*+$", "").trim

// ------------------------- Priority scoring ----------------------------------

// scoreNode is cheap + local (no global scans).
// parentScore is used only for near-sink propagation (K in documentation).
def scoreNode(n: StoredNode, cfg: Args, anchorFile: String, anchorLine: Int, parentScore: Int): Int = {
  var s = 0

  // Anchor proximity bonus (same file)
  val f = loc(n)
  val l = ln(n)
  if (anchorFile != null && anchorFile.nonEmpty && anchorLine > 0 && f == anchorFile && l > 0) {
    val dist = Math.abs(l - anchorLine)
    if (dist <= cfg.anchorNearHiWin) s += cfg.scoreAnchorNearHi
    else if (dist <= cfg.anchorNearLoWin) s += cfg.scoreAnchorNearLo
  }

  n match {
    case c: Call =>
      val nm = safeStr(c.name)
      if (isSensitiveCallName(nm, cfg)) s += cfg.scoreSensitiveCall
      if (isPtrOpCall(c))               s += cfg.scorePtrOp
      if (NUMERIC_OPS.contains(nm))     s += cfg.scoreArith
      if (CMP_OPS.contains(nm))         s += cfg.scoreCompare
      if (nm == Operators.assignment)   s += cfg.scoreAssign

    case _: ControlStructure =>
      s += cfg.scoreCtrl

    case _: Return =>
      s += cfg.scoreReturn

    case p: MethodParameterIn =>
      s += cfg.scoreCallBoundary
      if (isPointerLikeType(typeFullNameOf(p))) s += cfg.scorePtrVar

    case lcl: Local =>
      if (isPointerLikeType(typeFullNameOf(lcl))) s += cfg.scorePtrVar

    case mem: Member =>
      if (isPointerLikeType(typeFullNameOf(mem))) s += cfg.scorePtrVar

    case _ => ()
  }

  // Near-sink propagation (K)
  if (parentScore >= cfg.nearSinkThreshold) s += cfg.nearSinkBonus

  if (s < 0) 0 else s
}

// ------------------------- PQ mechanics --------------------------------------

case class Work(n: StoredNode, depth: Int, dir: String, callDepth: Int, score: Int) // dir = "back" | "fwd"

// Highest score first; tie-break: shallower depth, smaller callDepth
implicit val workOrdering: Ordering[Work] =
  Ordering.by[Work, (Int, Int, Int, Long)](w => (w.score, -w.depth, -w.callDepth, -w.n.id))

def enqueue(
  pq: mutable.PriorityQueue[Work],
  child: StoredNode,
  depth: Int,
  dir: String,
  callDepth: Int,
  parentScore: Int,
  cfg: Args,
  anchorFile: String,
  anchorLine: Int,
  extraBoost: Int = 0
): Unit = {
  if (child == null) return
  val base = scoreNode(child, cfg, anchorFile, anchorLine, parentScore)
  val sc = base + extraBoost

  val key = (child.id, dir, callDepth)
  val prev = bestQueuedScore.getOrElse(key, Int.MinValue)

  // Only enqueue if strictly better than existing queued score for same key
  if (sc > prev) {
    bestQueuedScore(key) = sc
    pq.enqueue(Work(child, depth, dir, callDepth, sc))
  }
}

// ------------------------- Guards / CFG context ------------------------------

def maybeEnqueueGuards(
  n: StoredNode,
  cfg: Args,
  pq: mutable.PriorityQueue[Work],
  d: Int,
  dir: String,
  callDepth: Int,
  parentScore: Int,
  anchorFile: String,
  anchorLine: Int,
  extraBoost: Int
): Unit = {
  if (!cfg.cfgGuards) return

  val nodeDeclIds = declIdsInAst(n)

  val guards: List[ControlStructure] = n match {
    case c: CfgNode =>
      Try(c.cfgIn.collect { case cs: ControlStructure => cs }.l).getOrElse(Nil)
    case e: Expression =>
      Try(e.cfgIn.collect { case cs: ControlStructure => cs }.l).getOrElse(Nil)
    case _ => Nil
  }

  if (guards.isEmpty) return

  val (relevant, other) =
    if (nodeDeclIds.nonEmpty)
      guards.partition(cs => declIdsInCond(cs).intersect(nodeDeclIds).nonEmpty)
    else (Nil, guards)

  val selected = (relevant ++ other).distinct.take(cfg.maxGuards)
  selected.foreach { cs =>
    addEntry(cs, cfg)
    cs.condition.l.foreach { cond =>
      enqueue(pq, cond, d+1, dir, callDepth, parentScore, cfg, anchorFile, anchorLine, extraBoost = extraBoost)
    }
  }
}

// include tiny cfg neighborhood for sensitive ops (bounded by cfgSteps)
def maybeEnqueueCfgNeighbors(
  n: StoredNode,
  cfg: Args,
  pq: mutable.PriorityQueue[Work],
  d: Int,
  dir: String,
  callDepth: Int,
  parentScore: Int,
  anchorFile: String,
  anchorLine: Int,
  extraBoost: Int
): Unit = {
  if (!cfg.cfgNeighbors || cfg.cfgSteps <= 0) return

  val wantsCfg = n match {
    case c: Call => isSensitiveCallName(safeStr(c.name), cfg) || isPtrOpCall(c)
    case _       => false
  }
  if (!wantsCfg) return

  def stepMany(start: StoredNode, steps: Int, f: StoredNode => List[StoredNode]): List[StoredNode] = {
    var cur = List(start)
    val out = mutable.ListBuffer.empty[StoredNode]
    var i = 0
    while (i < steps) {
      val nxt = cur.flatMap(f).distinct
      out ++= nxt
      cur = nxt
      i += 1
    }
    out.toList
  }

  val prev = stepMany(n, cfg.cfgSteps, cfgPrevNodes)
  val next = stepMany(n, cfg.cfgSteps, cfgNextNodes)
  (prev ++ next).distinct.foreach { nn =>
    enqueue(pq, nn, d+1, dir, callDepth, parentScore, cfg, anchorFile, anchorLine, extraBoost = extraBoost)
  }
}

// ------------------------- Field access context (type-scoped) ----------------

def enqueueFieldContext(
  c: Call,
  cfg: Args,
  pq: mutable.PriorityQueue[Work],
  d: Int,
  dir: String,
  callDepth: Int,
  parentScore: Int,
  anchorFile: String,
  anchorLine: Int,
  extraBoost: Int
): Unit = {
  // base object
  val baseOpt = Try(c.argument(1)).toOption
  baseOpt.foreach(b => enqueue(pq, b, d+1, dir, callDepth, parentScore, cfg, anchorFile, anchorLine, extraBoost))

  if (!cfg.structDecls) return

  val fieldNameOpt: Option[String] =
    Try(c.argument(2)).toOption.flatMap {
      case fi: FieldIdentifier => Some(fi.canonicalName)
      case id: Identifier      => Some(id.name)
      case _                   => None
    }

  val baseTypeOpt: Option[String] =
    baseOpt.flatMap {
      case l: Local             => Option(l.typeFullName)
      case p: MethodParameterIn => Option(p.typeFullName)
      case m: Member            => Option(m.typeFullName)
      case id: Identifier       => Try(id.refsTo.l.headOption.map(typeFullNameOf)).toOption.flatten
      case _             => None
    }.map(stripPtr).filter(_.nonEmpty)

  (fieldNameOpt, baseTypeOpt) match {
    case (Some(fname), Some(tfn)) =>
      val tds = {
        val a = cpg.typeDecl.fullNameExact(tfn).l
        if (a.nonEmpty) a else cpg.typeDecl.nameExact(tfn).l
      }
      tds.flatMap(td => td.member.nameExact(fname).l).take(5).foreach { m =>
        addEntry(m, cfg)
      }
    case _ => ()
  }
}

// ------------------------- Sink-neighborhood expansion ------------------------
// When we visit a sink-like call/op, explicitly pull the provenance/check context.
// This is meant to catch common CVE fix patterns:
//   - bounds check added/changed around memcpy/strncpy/read/alloc/indexing
//   - null checks added around deref/field access
//   - size/cast fixes near arithmetic feeding lengths
//
// Implementation (cheap):
//   - Look inside call argument AST for identifiers.
//   - Enqueue those identifiers (boosted).
//   - Enqueue their referenced decls via refsTo (boosted).
//   - Let normal traversal (defs/uses, ddgIn/out, guards) do the rest, but with boost.
//
// Caps: SINK_MAX_ARG_IDS, SINK_MAX_DECLS.
def sinkNeighborhoodExpand(
  c: Call,
  cfg: Args,
  pq: mutable.PriorityQueue[Work],
  d: Int,
  dir: String,
  callDepth: Int,
  parentScore: Int,
  anchorFile: String,
  anchorLine: Int,
  extraBoost: Int
): Unit = {
  if (!cfg.sinkNeighborhood) return

  val idsRaw: List[Identifier] =
    Try(c.argument.ast.isIdentifier.l).getOrElse(Nil)

  // Dedup by id, cap
  val ids = idsRaw.groupBy(_.id).values.map(_.head).toList.sortBy(_.id).take(cfg.sinkMaxArgIds)

  // Enqueue identifiers (so Identifier-case can refsTo decls; also helps ddg edges attach)
  ids.foreach { id =>
    enqueue(pq, id, d+1, dir, callDepth, parentScore, cfg, anchorFile, anchorLine, extraBoost = extraBoost)
  }

  // Pull referenced decls (locals/params/members) explicitly with boost
  val declsRaw: List[StoredNode] =
    ids.flatMap(id => Try(id.refsTo.l).getOrElse(Nil).collect { case sn: StoredNode => sn })

  val decls = declsRaw.groupBy(_.id).values.map(_.head).toList.sortBy(_.id).take(cfg.sinkMaxDecls)
  decls.foreach { decl =>
    enqueue(pq, decl, d+1, dir, callDepth, parentScore, cfg, anchorFile, anchorLine, extraBoost = extraBoost)
  }
}

// ------------------------- BFS core (best-first PQ) --------------------------

def bfs(cfg: Args, seeds: List[Work], anchorFile: String, anchorLine: Int): Unit = {
  val pq = mutable.PriorityQueue.empty[Work]
  seeds.foreach(pq.enqueue(_))

  val doBack = cfg.mode == "backward" || cfg.mode == "both"
  val doFwd  = cfg.mode == "forward"  || cfg.mode == "both"

  while (pq.nonEmpty && seenNodesDir.size < cfg.maxNodes) {
    val w = pq.dequeue()
    val n = w.n; val d = w.depth; val dir = w.dir; val callDepth = w.callDepth; val sc = w.score

    if (n == null) { /* skip */ }
    else if (d > cfg.maxDepth) { /* skip */ }
    else if (seenNodesDir((n.id, dir))) { /* skip */ }
    else {
      seenNodesDir += ((n.id, dir))
      addEntry(n, cfg)

      // Determine whether this node is "sink-like" (sensitive call or ptr op)
      val isSinkNode: Boolean = n match {
        case c: Call => isSensitiveCallName(safeStr(c.name), cfg) || isPtrOpCall(c)
        case _       => false
      }
      val sinkBoost = if (cfg.sinkNeighborhood && isSinkNode) cfg.sinkNeighborhoodBoost else 0

      // Pull guards/cfg context; boost if sink-like
      maybeEnqueueGuards(n, cfg, pq, d, dir, callDepth, sc, anchorFile, anchorLine, extraBoost = sinkBoost)
      maybeEnqueueCfgNeighbors(n, cfg, pq, d, dir, callDepth, sc, anchorFile, anchorLine, extraBoost = sinkBoost)

      // Node-type expansions
      n match {

        // Locals: in backward direction, pull defining assignments precisely
        case l: Local =>
          if (doBack && dir == "back") {
            assignmentDefsForLocal(l).foreach { asn =>
              if (!seenCalls(asn.id)) {
                seenCalls += asn.id
                addEntry(asn, cfg)
                Try(asn.argument(2)).toOption.foreach { rhs =>
                  enqueue(pq, rhs, d+1, "back", callDepth, sc, cfg, anchorFile, anchorLine, extraBoost = 0)
                }
              }
            }
          }

          // Forward-use fallback only in forward direction
          if (doFwd && dir == "fwd") {
            enclosingMethodOf(l).foreach { m =>
              val uses = forwardUsesForDecl(l, m, ln(l), limit = 20)
              uses.foreach(u => enqueue(pq, u, d+1, "fwd", callDepth, sc, cfg, anchorFile, anchorLine))
            }
          }

        // Parameters: backward callers mapping + forward-use fallback
        case p: MethodParameterIn =>
          if (doBack && dir == "back") {
            assignmentDefsForParam(p).foreach { asn =>
              if (!seenCalls(asn.id)) {
                seenCalls += asn.id
                addEntry(asn, cfg)
                Try(asn.argument(2)).toOption.foreach(rhs => enqueue(pq, rhs, d+1, "back", callDepth, sc, cfg, anchorFile, anchorLine))
              }
            }

            if (cfg.allowCrossCalls && !cfg.intraMethodOnly && callDepth < cfg.maxCallDepth) {
              val mOpt = Try(Option(p.method)).toOption.flatten
              mOpt.foreach { m =>
                if (!isExternalMethod(m)) {
                  val callSites = m.callIn.l.take(cfg.maxCallSites)
                  callSites.foreach { call =>
                    if (!seenCalls(call.id)) { seenCalls += call.id; addEntry(call, cfg) }
                    val idx = p.order
                    Try(call.argument(idx)).toOption.foreach { arg =>
                      enqueue(pq, arg, d+1, "back", callDepth + 1, sc, cfg, anchorFile, anchorLine)
                    }
                  }
                }
              }
            }
          }

          if (doFwd && dir == "fwd") {
            enclosingMethodOf(p).foreach { m =>
              val uses = forwardUsesForDecl(p, m, ln(p), limit = 20)
              uses.foreach(u => enqueue(pq, u, d+1, "fwd", callDepth, sc, cfg, anchorFile, anchorLine))
            }
          }

        // Identifiers: jump to referenced decls; forward-use fallback works via decl nodes
        case id: Identifier =>
          Try(id.refsTo.l).getOrElse(Nil).foreach { decl =>
            enqueue(pq, decl, d+1, dir, callDepth, sc, cfg, anchorFile, anchorLine)
          }

          // Optional: if forward dir and id itself is late, can still expand decl uses
          if (doFwd && dir == "fwd") {
            enclosingMethodOf(id).foreach { m =>
              Try(id.refsTo.l).getOrElse(Nil).foreach { decl =>
                val uses = forwardUsesForDecl(decl, m, ln(id), limit = 20)
                uses.foreach(u => enqueue(pq, u, d+1, "fwd", callDepth, sc, cfg, anchorFile, anchorLine))
              }
            }
          }

        // Field access: add base + type-scoped member decls
        case c: Call if c.name == Operators.fieldAccess =>
          enqueueFieldContext(c, cfg, pq, d, dir, callDepth, sc, anchorFile, anchorLine, extraBoost = sinkBoost)

        // Calls (general): include args; optionally call->callee; plus sink neighborhood expansion
        case c: Call =>
          val isSinkCall = isSensitiveCallName(safeStr(c.name), cfg) || isPtrOpCall(c)
          val argBoost = if (cfg.sinkNeighborhood && isSinkCall) cfg.sinkNeighborhoodBoost else 0

          // Always expand arguments (critical for C/C++)
          c.argument.l.foreach(arg => enqueue(pq, arg, d+1, dir, callDepth, sc, cfg, anchorFile, anchorLine, extraBoost = argBoost))

          // Sink neighborhood: explicitly pull arg identifiers + decls (+ boosted guards already handled above)
          if (cfg.sinkNeighborhood && isSinkCall) {
            sinkNeighborhoodExpand(c, cfg, pq, d, dir, callDepth, sc, anchorFile, anchorLine, extraBoost = cfg.sinkNeighborhoodBoost)
          }

          // Inter-procedural: call -> callee (seed formal params in forward dir)
          if (cfg.allowCrossCalls && !cfg.intraMethodOnly && doFwd && callDepth < cfg.maxCallDepth) {
            val callees = resolveCallees(c).filterNot(isExternalMethod).take(cfg.maxCallees)
            callees.foreach { callee =>
              val params = callee.parameter.l.sortBy(_.order)
              val args   = c.argument.l.sortBy(_.order)
              args.zip(params).foreach { case (_, pIn) =>
                // If call is sink-like, boost crossing into callee params too.
                val crossBoost = if (cfg.sinkNeighborhood && isSinkCall) cfg.sinkNeighborhoodBoost else 0
                enqueue(pq, pIn, d+1, "fwd", callDepth + 1, sc, cfg, anchorFile, anchorLine, extraBoost = crossBoost)
              }
            }
          }

        // Control structures: include conditions
        case cs: ControlStructure =>
          cs.condition.l.foreach(cond => enqueue(pq, cond, d+1, dir, callDepth, sc, cfg, anchorFile, anchorLine))

        case _ => ()
      }

      // Directional DDG expansion (core slicing edges)
      // If current node is sink-like, boost its DDG neighbors so “provenance/checks” rise in priority.
      val ddgExtra = if (cfg.sinkNeighborhood && isSinkNode) cfg.sinkNeighborhoodBoost else 0

      if (doBack && dir == "back") {
        followBackward(n).foreach(nn => enqueue(pq, nn, d+1, "back", callDepth, sc, cfg, anchorFile, anchorLine, extraBoost = ddgExtra))
      }
      if (doFwd && dir == "fwd") {
        followForward(n).foreach(nn => enqueue(pq, nn, d+1, "fwd", callDepth, sc, cfg, anchorFile, anchorLine, extraBoost = ddgExtra))
      }
    }
  }
}

// ------------------------- Anchor seeding & output ---------------------------

def makeSeedsForAnchor(cfg: Args, anchors: List[StoredNode], anchorFile: String, anchorLine: Int): List[Work] = {
  def seedFor(a: StoredNode, dir: String): Work = {
    val sc = scoreNode(a, cfg, anchorFile, anchorLine, parentScore = 0)
    Work(a, 1, dir, 0, sc)
  }

  val back = anchors.map(a => seedFor(a, "back"))
  val fwd  = anchors.map(a => seedFor(a, "fwd"))

  cfg.mode match {
    case "backward" => back
    case "forward"  => fwd
    case "both"     => back ++ fwd
    case _          => back
  }
}

def padWithContext(anchorFile: String, anchorLine: Int, selected: Set[(String, Int)], cfg: Args): Set[(String, Int)] = {
  if (selected.size >= cfg.minLines) selected
  else {
    val ctx = ((anchorLine - cfg.contextPad) to (anchorLine + cfg.contextPad))
      .filter(_ > 0)
      .map(l => (anchorFile, l))
      .toSet
    selected ++ ctx
  }
}

def buildOrderedEntries(anchorFile: String, requestedLine: Int, anchorActualLine: Int, cfg: Args): List[SliceEntry] = {
  val baseSet = accLines.toSet
  val ensured = baseSet + (anchorFile -> anchorActualLine)
  val padded  = padWithContext(anchorFile, requestedLine, ensured, cfg)

  padded.toList
    .sortBy { case (f, l) => (f, l) }
    .map { case (f, l) =>
      val lineTxt =
        if (cfg.useLineText) {
          val t = getLineText(f, l)
          if (t != null && t.nonEmpty) t else ""
        } else ""

      val hint = codeHint.getOrElse((f, l), "")
      val finalTxt =
        if (lineTxt.nonEmpty) lineTxt
        else if (hint.nonEmpty) hint
        else ""

      SliceEntry(f, l, finalTxt)
    }
}

def writeRecord(out: java.io.PrintWriter, anchor: StoredNode, ordered: List[SliceEntry]): Unit = {
  val anchorFn = loc(anchor)
  val jSlices: Value = Arr.from(
    ordered.map(e => Arr(Str(e.file), Num(e.line.toDouble), Str(e.code)))
  )
  val json = Obj(
    "anchor_line_number"   -> Num(ln(anchor).toDouble),
    "anchor_filename"      -> Str(anchorFn),
    "anchor_function_name" -> Str(enclosingMethodOf(anchor).map(_.name).getOrElse("")),
    "slices"               -> jSlices
  )
  out.println(json.render())
}

// ------------------------- Per-anchor runner ---------------------------------

def resetPerAnchorState(): Unit = {
  seenNodesDir.clear()
  seenCalls.clear()
  accLines.clear()
  bestQueuedScore.clear()
  // keep fileCache across anchors for speed
  codeHint.clear()
}

def runForAnchor(cfg: Args, out: java.io.PrintWriter, filePath: String, requestedLine: Int): Unit = {
  val seeds = seedsAtOrNear(requestedLine, Some(filePath), cfg.searchPad, cfg.maxSeeds)
  if (seeds.isEmpty) {
    System.err.println(s"[slice_by_anchor_line_pq_sink] No seed nodes near line $requestedLine in file $filePath")
    return
  }

  val anchor = seeds.head // snapped anchor (metadata)
  val anchorFile = loc(anchor)
  val anchorActualLine = ln(anchor)

  resetPerAnchorState()

  val seedWorks = makeSeedsForAnchor(cfg, seeds, anchorFile, requestedLine)
  bfs(cfg, seedWorks, anchorFile, requestedLine)

  val ordered = buildOrderedEntries(anchorFile, requestedLine, anchorActualLine, cfg)

  writeRecord(out, anchor, ordered)
  println(s"[+] Wrote slice for $filePath:$requestedLine to ${cfg.outFile} (lines: ${ordered.size}, visited(dir-aware): ${seenNodesDir.size})")
}

// ------------------------- Batch runner --------------------------------------

def runFromAnchorsFile(cfg: Args, out: java.io.PrintWriter, anchorsPath: String): Unit = {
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
            case Some(reqLine) => runForAnchor(cfg, out, f, reqLine)
            case None          => System.err.println(s"[slice_by_anchor_line_pq_sink] Could not parse line number in '$line'")
          }
        } else {
          System.err.println(s"[slice_by_anchor_line_pq_sink] Invalid anchor spec (expected FILE:LINE): '$line'")
        }
      }
    }
  } finally src.close()
}

// ------------------------- Entrypoint ----------------------------------------

val cfg = parseArgs()

if (cfg.sensitiveApis.nonEmpty) {
  println(s"[slice_by_anchor_line_pq_sink] Loaded ${cfg.sensitiveApis.size} extra sensitive API names (SENSITIVE_APIS / SENSITIVE_APIS_FILE).")
}
println(s"[slice_by_anchor_line_pq_sink] SINK_NEIGHBORHOOD=${if (cfg.sinkNeighborhood) 1 else 0}  SINK_NEIGHBORHOOD_BOOST=${cfg.sinkNeighborhoodBoost}")

val out = new java.io.PrintWriter(new java.io.FileOutputStream(cfg.outFile, /*append*/ true))
try {
  cfg.anchorsFile match {
    case Some(path) if path.nonEmpty =>
      println(s"[slice_by_anchor_line_pq_sink] Batch mode ANCHORS_FILE=$path  OUT_FILE=${cfg.outFile}")
      runFromAnchorsFile(cfg, out, path)

    case _ =>
      val filePath = cfg.file.getOrElse {
        System.err.println("ERROR: FILE must be set for single-anchor mode (when ANCHORS_FILE is not used).")
        sys.exit(2); ""
      }
      println(s"[slice_by_anchor_line_pq_sink] Single-anchor mode for $filePath:${cfg.anchorLine}  OUT_FILE=${cfg.outFile}")
      runForAnchor(cfg, out, filePath, cfg.anchorLine)
  }
} finally {
  out.close()
}
