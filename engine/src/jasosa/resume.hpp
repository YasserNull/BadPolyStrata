// src/jasosa/resume.hpp - strata-poly --resume-ids FILE --resume-at K: the first K token ids of an earlier run.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::poly::jasosa {

/// The first K ids of the first line of FILE (comma-separated generated ids, the line a run prints first, as in
/// regress/expected/*.ids).  Throws std::runtime_error when the file cannot be read or has no ids, std::invalid_argument
/// on an id it cannot read, and std::out_of_range when K is below 0 or above the number of ids in the file.
std::vector<int32_t> load_resume_ids(const std::string& path, long long k);

/// The same from the text of that line.
std::vector<int32_t> parse_resume_ids(const std::string& line, long long k);

}  // namespace strata::poly::jasosa
