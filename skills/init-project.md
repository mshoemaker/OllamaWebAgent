---
description: Study a project and write a short CLAUDE.md that future sessions load automatically
when_to_use: when the user wants project notes or a CLAUDE.md / AGENTS.md created or refreshed
args: project folder (default is the current folder) and anything to emphasize
---
Write project notes for the folder I name, or the current folder.
1. Check for `AGENTS.md`, `CLAUDE.md` or `GEMINI.md`. If one exists, read it and improve that file, keeping everything the user wrote that is still true. Otherwise create `CLAUDE.md`.
2. Look before writing: `list_files`, the README, and the build files (`*.sln`, `*.csproj`, `pyproject.toml`, `package.json`, `CMakeLists.txt`, scripts). Then read the main entry point and 2-4 of the most important source files.
3. Write these sections, leaving out any you have no facts for:
   - **What this is** (1-2 sentences)
   - **Commands** to build, run and test, copied from files you read
   - **Layout** (key folders and files, one line each)
   - **How it fits together** (the main flow, and things that are not obvious from file names)
   - **Conventions and gotchas** you actually saw

Keep it under 3000 characters. Never invent a command or a rule, and never copy in passwords, keys or tokens. List anything you could not confirm in your reply, not in the file.
