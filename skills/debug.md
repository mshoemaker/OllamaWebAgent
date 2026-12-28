---
description: Find and fix the real cause of an error, crash, or wrong result, then prove the fix
when_to_use: when something fails, crashes, or gives wrong output and the cause is not already known
args: the error message, failing command, or what goes wrong
---
Debug the problem I describe. Work in this order and do not skip steps:
1. **Reproduce:** run the failing command or test and read the full error. If you can't run it, say so and work from the code.
2. **Locate:** open the file and line in the error with `read_file`. Use `grep_files` to follow where the bad value or call comes from.
3. **Explain:** state the cause in one or two sentences, naming the file, the line and the evidence. If you are not sure, run one small check that would prove you wrong. Do not guess.
4. **Fix:** make the smallest edit that removes the cause. Do not hide the error with a broad try/except, and do not weaken or delete a test.
5. **Prove it:** run the same command from step 1 again, then any related tests.

If two fixes in a row don't work, stop, undo your failed attempts, and tell me what you learned.
Finish with: the cause, what you changed, and the real output that shows it works.
