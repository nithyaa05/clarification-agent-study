# Next steps

Plan agreed on 2026-12-08: run Claude Haiku 5.5 and Qwen2.5-7B, skip CLAMBER, then write the report.
Steps marked **(Claude)** are done by Claude Code in this repo; the others are yours.

## Part A: Haiku results (Claude, about 1 hour, about $2-5)

- [ ] **A1 (Claude).** Calibrate thresholds and run all five policies on the 90 test examples.
- [ ] **A2 (Claude).** Make the results tables and the question-rate vs error-rate chart.
- [ ] **A3 (you).** Look at the tables. Ask about anything that looks odd.

## Part B: Qwen results on Kaggle (you, free, about half a day mostly waiting)

Do one step at a time. If anything shows an error, copy it to Claude and stop.

### B1. One-time setup
1. Make an account at kaggle.com.
2. Click your profile picture, then **Settings**, and **verify your phone number**. (Without this, Kaggle won't give you a GPU or internet.)
3. Click **Create**, then **New Notebook**.
4. In the right-hand panel, under **Session options**:
   - **Accelerator:** choose **GPU T4 x2**. (Not P100: it does not work with the software.)
   - **Internet:** turn **on**.

### B2. Run these cells one at a time
To make a cell: click **+ Code**, paste, then press **Shift+Enter** to run it. Wait for each to finish (the spinner stops) before the next.

**Cell 1: download the code and install software (about 5 minutes)**
```python
!git clone -b clarification-policies https://github.com/nithyaa05/clarification-agent-study.git
%cd clarification-agent-study
!pip install -q vllm==0.11.0 "tau_bench @ git+https://github.com/sierra-research/tau-bench@59a200c6d575d595120f1cb70fea53cef0632f6b" PyYAML matplotlib
```

**Cell 2: start the Qwen model in the background (returns right away)**
```python
!nohup vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 --seed 0 --tensor-parallel-size 2 --dtype half --max-model-len 16384 > vllm.log 2>&1 &
```

**Cell 3: wait until the model is ready (5-15 minutes the first time; prints `ready`)**
```python
import time, urllib.request
for _ in range(90):
    try:
        urllib.request.urlopen("http://localhost:8000/v1/models"); print("ready"); break
    except Exception:
        time.sleep(10)
else:
    print(open("vllm.log").read()[-3000:])
```
If it prints an error with "out of memory": in Cell 2 change `16384` to `12288`, run Cell 2 again, then Cell 3.

**Cell 4: small test on 6 examples (a few minutes)**
```python
!python experiments.py run --model open --policies prompted --limit 6
```
**Checkpoint:** copy the output to Claude before going on. If Qwen is failing for a code reason, Claude fixes it first (you would then rerun Cell 1 to get the fix).

**Cell 5: the full run (3-6 hours; keep the browser tab open)**
```python
!python experiments.py calibrate --model open --workers 4
!python experiments.py run --model open --workers 4
```

**Cell 6: package the results**
```python
!zip -qr /kaggle/working/qwen_results.zip results .cache logs
```
Run Cell 6 now and then during a long run too: if the session stops, everything not zipped is lost.

### B3. Hand the results over
- [ ] Open the **Output** panel on the right, download `qwen_results.zip`, and put it in this project folder.
- [ ] Tell Claude: "the Qwen results are in qwen_results.zip". Claude unpacks them and redraws the tables and chart with both models.

## Part C: The report (you and Nithyaa, with Claude drafting)

The draft is `report/report_draft.md`. Sections that exist: Introduction, Related work, Dataset preparation, Evaluation methodology, Error analysis (empty), Limitations.

- [ ] **C1 (Claude).** Draft a **Methods** section: the five policies, the two models, how thresholds were tuned on the calibration set, the confirmation message type and the relabel step.
- [ ] **C2 (Claude).** Draft **Results** from the tables and chart: overall, by ambiguity type, by risk level, and the question-rate vs error-rate tradeoff.
- [ ] **C3 (Claude).** Fill in **Error analysis** from `results/*/failures.json`, with counts and two or three real examples.
- [ ] **C4 (Claude).** Update **Limitations**: fixed simulated user instead of an LLM user, retail only, CLAMBER dropped for time and compute, the relabel step, small sample (90 examples, 3 per source task).
- [ ] **C5 (you).** Read every section and rewrite anything that doesn't sound like you or that you can't explain. You will be asked about it.
- [ ] **C6 (you).** Check the course's report requirements (length, template, required sections) and fit the draft to them.
- [ ] **C7 (you).** Decide with Nithyaa who presents what.

## Decisions made
- CLAMBER is out of scope. Keep it in Related work as motivation, and say in Limitations that the transfer check was not run.
- The API model is Claude Haiku 5.5 (cost). An Opus 5.5 trial on 6 examples is in `results/opus-trial/` if a comparison is wanted.
