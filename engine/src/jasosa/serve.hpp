// src/jasosa/serve.hpp - jasosa for one request of strata-poly --serve: the JASOSA line the server sends before a GEN,
// and the lines strata-poly prints about it after the answer.  The STRATA_JASOSA_* settings at start still work with
// one prompt only; this is how a server asks for the spy, notes and a trace per request.
//
//   JASOSA [run=FILE.jssa]... [notes=MAX:WAIT] [trace=FILE.jstr] [log=FILE.jsonl] [follow=ID,ID,...]
//          [capture=FILE.jstr layers=L1,L2,...]
//     -> JASOSA ok records=N notes=on|off trace=yes|no     (or ERR JASOSA: why)
//
// follow= replays an answer that was written before: its ids are taken in place of the picks, one at a time through
// the same path, so the trace holds the model's own logits and rows at each of them.  The answer is those ids and no
// more (GEN's max_new is set to their count).  It is for a trace or a log, so it is refused with run=.
//
// capture= with layers= (FACTS.md) writes the prompt's rows at those middle layers as a trace: a step per new prompt
// token, by position, its `picked` the prompt's own token there.  The answer is not kept; send GEN with max_new 1.
//
// It holds for the next GEN only (not BGEN, not while batch slots write, temperature 0 only); a second JASOSA line
// before it takes the first one's place.  run= may come several times: the files are one set (load_many).  A path
// must not hold white space.  After that GEN's last T line and before its DONE, strata-poly prints:
//
//   JNOTE STEP INDEX FILE      a note went in at this answer step: record INDEX of FILE (the path as sent)
//   JSPY ACTED TOKENS          the spy acted on ACTED of the TOKENS it saw
//   JTRACE STEPS FILE          the trace was written, with STEPS steps
//   JCAPTURE STEPS FIRST FILE  the capture was written: STEPS new prompt tokens from position FIRST (-1: none)
//   JFACT ROWS MISSED          fact records (FACTS.md): the prompt rows they saw (all layers), and the rows the engine
//                              could not copy (0 when every new token's row came)
//   JFACTSCORE INDEX SCORE FILE   each fact record's best score on the prompt ("nan": no row of its layer came)
#pragma once

#include "hook.hpp"

#include <string>
#include <vector>

namespace strata::poly::jasosa {

struct ServeJasosa {
    HookSettings settings;
    std::vector<int32_t> follow;   ///< follow=: the answer's ids to replay ([] : pick as usual)
};

/// The JASOSA line read.  Throws std::invalid_argument with what is wrong: an unknown key, a value it cannot read, a
/// path with white space, no key at all, one file named twice, follow= with run= or without trace= or log=, an id
/// below 0.
ServeJasosa parse_serve_line(const std::string& line);

/// The reply to a JASOSA line the engine took: "JASOSA ok records=N notes=on|off trace=yes|no".
std::string serve_ok_line(const Hook& h, const HookSettings& s);

/// The JNOTE, JSPY and JTRACE lines for the answer the hook ran (call after finish()).  `acted`/`seen`: the spy's
/// counts, which the engine keeps.
std::vector<std::string> serve_result_lines(const Hook& h, const HookSettings& s, long long acted, long long seen);

}  // namespace strata::poly::jasosa
