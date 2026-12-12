# Write-up (fill in with your own words before submitting)

## Architecture
(Describe the graph above, each state field, and why numbers are computed in Python while the LLM tags and narrates.)

## Human-in-the-loop
(`interrupt()` in `ask_user`; checkpoint saved under `thread_id`; `Command(resume=...)` re-enters the node and returns the answer. Blank/vague answers → assumption logged in run notes.)

## Failure modes
(Be honest: see README limitations; add what you observe in your own sample runs.)

## What's next
(Plan-approval second pause, web UI, Store for currency preference, per-posting full descriptions, FX conversion.)
