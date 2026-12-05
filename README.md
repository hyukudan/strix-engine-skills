# Engine agent skills

Three skills for coding agents (Claude Code, Codex, any host that reads `SKILL.md` folders) that
work on this engine's performance. Anyone improving the engine can use them; none of them needs a
particular lab, account or machine.

| Skill | Use it when | Ships |
|---|---|---|
| [strix-engine-kb](strix-engine-kb/SKILL.md) | You need a fact: device bandwidth and matrix peaks, launch and gap costs, the EXACT / FAST / TURBO tiers, or where a kernel family lives in the shared core. | reference notes |
| [engine-roofline](engine-roofline/SKILL.md) | You have a receipt (step family timer lines or a rocprofv3 kernel trace) and need ms per family, the floor and % of roofline, ranked by time over budget. | `family_roofline.py` + tests + example inputs |
| [engine-optimize](engine-optimize/SKILL.md) | You are making a family faster: find the cause with file:line and one decisive check, fix it in the shared core, keep EXACT bitwise, gate FAST, measure safely. | `precheck_diff.py` + tests |

The knowledge base holds facts once; the two workflow skills hold process and point to it.

## Install

Copy (or symlink) each skill folder into your agent's skills directory, keeping the three folders
side by side (the workflow skills read the knowledge base by relative path):

- Claude Code: `~/.claude/skills/<name>/` (user) or `<repo>/.claude/skills/<name>/` (project).
- Codex: `~/.agents/skills/<name>/` (user) or `<repo>/.agents/skills/<name>/` (repository), the
  documented local discovery locations
  ([OpenAI skill discovery](https://learn.chatgpt.com/docs/build-skills#where-codex-loads-local-skills)).

Whichever location you use, put all three skill folders in the same skills directory.

The scripts need Python 3.8+ and the standard library only. Run the tests with
`python -m unittest discover -s engine-roofline/scripts -p "test_*.py"` and the same for
`engine-optimize/scripts`.

## Credits

The idea and the layout of these skills (a knowledge-base router plus roofline, optimize and
measure workflows) come from [loom-skills](https://github.com/loom-fun/loom-skills) by AMD's Loom
team (loom-fun/loom-skills, MIT license). This is an independent implementation for this engine; see
[NOTICE](NOTICE) for the upstream license text and what was adapted.

## License

These skills are released under the MIT License; see [LICENSE](LICENSE). Upstream attribution is in
[NOTICE](NOTICE).
