---
description: Review local code or recent git diff for bugs, edge cases, and practical cleanup
when_to_use: before committing, after a multi-file change, or when the user asks for a review
args: file path, folder, or 'recent diff'
---
Review the code, file, or recent git changes I point you to.
Use `read_file`, `grep_files`, or `git diff` to inspect the actual code first.
Report only real, high-signal findings grouped by:
1. **Bugs / Edge Cases** (with exact file + line number)
2. **Safety / Reliability Issues** (error handling, resource leaks, Windows path/quoting gotchas)
3. **Quick Cleanups** (only high-value simplifications)

Skip stylistic nitpicks and keep the review crisp and actionable.
