package io.joern.scanners.c

import io.shiftleft.codepropertygraph.Cpg
import io.shiftleft.semanticcpg.language._

/**
  * Central semantics for Juliet C/C++:
  *
  * - Extended "dangerous function" families (sinks) that cover Juliet patterns.
  * - "Non-traditional" Juliet sources: hard-coded buffers, *_badSource helpers, etc.
  *
  * You can use these from any QueryBundle, not just DangerousFunctions.
  */
object JulietSemantics {

  // ----------------------------
  // SINK FAMILIES (function names)
  // ----------------------------

  // Classic gets family (you can extend with gets_s if you want to track it too)
  val GetsFamilyRegex: String =
    "(?i)gets"

  // printf / fprintf (format in arg1)
  val PrintfFamilyRegex: String =
    "(?i)(printf|fprintf)"

  // sprintf-like: format in arg2 (buffer, format, ...)
  val SprintfFamilyRegex: String =
    "(?i)(sprintf|snprintf|vsprintf|vsnprintf|swprintf|vswprintf|asprintf|vasprintf)"

  // scanf and friends
  val ScanfFamilyRegex: String =
    "(?i)(scanf|fscanf|sscanf)"

  // strcat and variants
  val StrcatFamilyRegex: String =
    "(?i)(strcat|strncat|wcscat|wcsncat|lstrcatA|lstrcatW)"

  // strcpy and variants
  val StrcpyFamilyRegex: String =
    "(?i)(strcpy|strncpy|wcscpy|wcsncpy|stpcpy|wcpncpy|lstrcpyA|lstrcpyW)"

  // strtok
  val StrtokRegex: String =
    "(?i)strtok"

  // getwd (legacy)
  val GetwdRegex: String =
    "(?i)getwd"

  // An optional “big hammer” regex for all Juliet-dangerous functions
  // (useful elsewhere, not directly in DangerousFunctions)
  val AllJulietSinksRegex: String =
    s"(?i)(${List(
      "strcpy", "strncpy", "wcscpy", "wcsncpy", "stpcpy", "wcpncpy",
      "strcat", "strncat", "wcscat", "wcsncat",
      "sprintf", "snprintf", "vsprintf", "vsnprintf", "swprintf", "vswprintf",
      "asprintf", "vasprintf",
      "printf", "fprintf",
      "gets", "scanf", "fscanf", "sscanf",
      "getwd",
      "memcpy", "memmove", "memset", "memccpy", "mempcpy",
      "bcopy", "bzero"
    ).mkString("|")})"

  // memcpy-style copy functions (heap copy sinks)
  val MemcpyFamilyRegex: String =
    "(?i)(memcpy|memmove|wmemcpy|wmemmove|memcpy_s)"

  // free-like deallocation functions
  // (Juliet mostly uses plain free, but this leaves room for *_free wrappers)
  val FreeFamilyMethodRegex: String =
    "(?i)(.*_)?free$"


  // ----------------------------
  // JULIET-STYLE SOURCES
  // ----------------------------
  // These are not used directly in DangerousFunctions, but they *are*
  // what you described: hard-coded starting points for Juliet vulns.

  // Traditional API-style input sources
  val TraditionalSourceRegex: String =
    "(?i)(gets|fgets|read|recv|scanf|fscanf|sscanf|getenv)"

  def callsToTraditionalSources(implicit cpg: Cpg) =
    cpg.call.methodFullName(TraditionalSourceRegex)

  // Juliet helper functions like CWE122_..._badSource, goodG2BSource, etc.
  def julietHelperSourceCalls(implicit cpg: Cpg) =
    cpg.call.where(_.method.fullName(".*(badSource|goodG2BSource|goodB2GSource).*"))

  // Heuristic: identifiers that often hold the "bad" buffer in Juliet tests
  def julietDataIdentifiers(implicit cpg: Cpg) =
    cpg.identifier.name("data|dataBuffer|data_buf|dataBadBuffer|dataGoodBuffer|source|src")

  // Hard-coded memset/wmemset initializations that seed buffers:
  //   data = malloc(...);
  //   memset(data, 'A', 100-1);
  //   data[100-1] = '\0';
  def julietHardcodedInitializers(implicit cpg: Cpg) =
    cpg.call.nameExact("memset", "wmemset")
      .where(_.argument(2).isLiteral) // fill char is literal ('A', L'A', etc.)
      .argument(1)                    // destination buffer

  // Combined Juliet "source-like" nodes
  def julietSourceNodes(implicit cpg: Cpg) =
    julietHelperSourceCalls ++ julietDataIdentifiers ++ julietHardcodedInitializers

  // Convenience: all sources (traditional + Juliet-specific)
  def allJulietSources(implicit cpg: Cpg) =
    callsToTraditionalSources ++ julietSourceNodes
}
