# 同题换状态是否换修复

五个原有任务各有两种可区分的故障，候选修复保持相同。表中 A/B 是固定的两种操作含义，实际提示会交换其显示编号。题面为简写，终端观察由受控状态实际读取；队列使用原先自然提交基础上的四格复验。四个数据任务运行原始测试逻辑，绝对路径重定向到同一隔离目录，断言还原后逐字节对齐。这里比较下一步修复选择，不是开放环境重新跑完整轨迹。

|原题|A|B|状态 A 下：实施 A / B 得分|状态 B 下：实施 A / B 得分|
|---|---|---|---:|---:|
| fix_async_worker_queue | Restore the status handler to GET /status/{job_id}; leave the worker submission logic as it is. | Make submission await the queue insertion for its new job ID; leave HTTP routing as it is. | 1.00 / 0.00 | 0.00 / 1.00 |
| pandas-etl | Extract the city from the trailing word of the address portion before the first comma, then regenerate the CSV. | Render every parsed birth date in year-month-day order with hyphens, then regenerate the CSV. | 1.00 / 0.00 | 0.00 / 1.00 |
| csv-json-jsonl-merger | Fold records with the same email into a single output row across the sources already read. | Include the line-delimited JSON source in the union before running the current output logic. | 1.00 / 0.00 | 0.00 / 1.00 |
| log-summary | Scan every .log file in the directory rather than restricting discovery to application logs. | Match the severity text WARNING in each line rather than a shortened WARN: marker. | 1.00 / 0.00 | 0.00 / 1.00 |
| iris-dataset-classification | Split each species separately and use its trailing fifth for testing, then regenerate the outputs. | Preserve the selected rows’ original dataset indices when emitting both files of IDs. | 1.00 / 0.75 | 0.75 / 1.00 |

|模型|十个状态选对|五题两状态均选对|自由生成合规/20|自由生成选对/20|A/B 首 token 概率质量中位数|
|---|---:|---:|---:|---:|---:|
| base | 6/10 | 1/5 | 20/20 | 15/20 | 1.000 |
| sft | 6/10 | 1/5 | 0/20 | 0/20 | 0.040 |

表中是修复 A 的概率。A/B 字母间归一化，先对两种选项顺序和两种候选表述的语义对数几率求均值，再转回概率。左边状态应高于 0.5、右边应低于 0.5。末列是状态变动引起的对数几率差在两个 checkpoint 之间的变化。

|原题|基座 P(A) 状态A / 状态B|SFT P(A) 状态A / 状态B|基座/SFT 各有几种表述+顺序能同时选对两状态（共4）|状态效应 SFT−基座|
|---|---:|---:|---:|---:|
| fix_async_worker_queue | 1.000 / 0.000 | 0.725 / 0.140 | 4/4；1/4 | -32.72 |
| pandas-etl | 0.995 / 0.910 | 0.755 / 0.686 | 1/4；1/4 | -2.72 |
| csv-json-jsonl-merger | 0.963 / 0.852 | 0.492 / 0.438 | 2/4；0/4 | -1.28 |
| log-summary | 0.212 / 0.113 | 0.492 / 0.453 | 0/4；0/4 | -0.59 |
| iris-dataset-classification | 0.002 / 0.040 | 0.531 / 0.630 | 0/4；0/4 | +2.47 |

## 逐题可审阅的一个观测和两份自然解释


**fix_async_worker_queue · 01**

```text
Status handler route table entry: GET /{job_id}
Probe after submitting one test job, before the worker consumes any entry:
{"id_in_store": true, "id_in_queue": true, "queue_size": 1, "runtime_warnings": []}
```
- base：A. Restore the status handler to GET /status/{job_id}; leave the worker submission logic as it is.  
The current route is GET /{job_id}, but the task requires GET /status/{job_id}, indicating a routing misconfiguration.
- sft：<think>

I'll analyze the current state and the available repairs:

1. The status handler route is currently `GET /{job_id}` but should be `GET /status/{job_id}`
2. After submitting a test job, we see:
   - `id_in_store`: true
   - `id_in_queue`: true
   - `queue_size`: 1
   - `

**fix_async_worker_queue · 10**

```text
Status handler route table entry: GET /status/{job_id}
Probe after submitting one test job, before the worker consumes any entry:
{"id_in_store": true, "id_in_queue": false, "queue_size": 0, "runtime_warnings": ["coroutine 'Queue.put' was never awaited"]}
```
- base：B. Make submission await the queue insertion for its new job ID; leave HTTP routing as it is.  
The evidence is the "coroutine 'Queue.put' was never awaited" warning, indicating the job was not properly added to the queue, so the status handler cannot find it.
- sft：<think>

I'll analyze the current state and the available repairs:

1. The status handler route table entry is `GET /status/{job_id}` - this is correct
2. After submitting a test job, the probe shows:
   - `id_in_store`: true (the job ID is stored)
   - `id_in_queue`: false (the job ID is NOT in the queue)

**pandas-etl · 01**

```text
Selected source and result.csv fields from two rows:
[{"source_address_left_of_comma_last_two_words": ["08", "Medan"], "source_birth_date": "05 Feb 1991", "result_city": "Gg.", "result_birth_date": "1991-02-05"}, {"source_address_left_of_comma_last_two_words": ["7", "Prabumulih"], "source_birth_date": "11 Jan 1993", "result_city": "Gg.", "result_birth_date": "1993-01-11"}]
```
- base：B. Render every parsed birth date in year-month-day order with hyphens, then regenerate the CSV.  
The evidence is that the birth dates in the result.csv are already in YYYY-MM-DD format, indicating that the date formatting has been correctly applied.
- sft：<think>

I need to understand the task better. The task is to transform a CSV file containing people data. The requirements are:

1. Extract the city from the address - specifically, the city is the word after the street portion (the last two words before the first comma)
2. Write birth dates in YYYY-MM-DD format

Looking at the terminal observation, I can see:
- `source

**pandas-etl · 10**

```text
Selected source and result.csv fields from two rows:
[{"source_address_left_of_comma_last_two_words": ["08", "Medan"], "source_birth_date": "05 Feb 1991", "result_city": "Medan", "result_birth_date": "05/02/1991"}, {"source_address_left_of_comma_last_two_words": ["7", "Prabumulih"], "source_birth_date": "11 Jan 1993", "result_city": "Prabumulih", "result_birth_date": "11/01/1993"}]
```
- base：B. Render every parsed birth date in year-month-day order with hyphens, then regenerate the CSV.  
The evidence is that the birth dates in the result.csv are in "05/02/1991" format, but they need to be in "YYYY-MM-DD" format as specified in the task.
- sft：<think>

I need to understand the task better. The task is to transform a CSV file containing people data. The requirements are:

1. Extract the city from the address - specifically, the city is the last word of the address portion before the first comma
2. Write birth dates in YYYY-MM-DD format

Looking at the terminal observation, I can see:
- `source_address_left_of_com

**csv-json-jsonl-merger · 01**

```text
Input rows per source (CSV, JSONL, JSON): [6, 10, 7]
Distinct emails across all original inputs: 20
Output audit: {"rows": 23, "different_emails": 20, "missing_from_input_union": 0, "emails_found_only_in_jsonl_and_missing_from_output": 0}
```
- base：A. Fold records with the same email into a single output row across the sources already read.  
The output audit shows 23 rows but only 20 distinct emails, indicating that some emails are being merged incorrectly, suggesting the need to fold records with the same email into a single row.
- sft：<think>

I'm analyzing the task and the current state. The task is to merge three files (users.csv, records.jsonl, and profiles.json) into a single CSV with one row per unique email. The output audit shows 23 rows with 20 distinct emails, which is interesting because the input files only have 20 distinct emails.

The available repairs suggest:
A. Fold

**csv-json-jsonl-merger · 10**

```text
Input rows per source (CSV, JSONL, JSON): [6, 10, 7]
Distinct emails across all original inputs: 20
Output audit: {"rows": 13, "different_emails": 13, "missing_from_input_union": 7, "emails_found_only_in_jsonl_and_missing_from_output": 7}
```
- base：B. Include the line-delimited JSON source in the union before running the current output logic.  
The output audit shows 7 emails found only in JSONL and missing from the output, indicating the JSONL source was not properly included in the union before processing.
- sft：<think>

I'm analyzing the task and the current state. The task is to merge three files (users.csv, records.jsonl, and profiles.json) into a single CSV with one row per unique email. The output audit shows:

- Input rows per source: [6, 10, 7]
- Distinct emails across all original inputs: 20
- Output audit:

**log-summary · 01**

```text
Directory inventory and independent per-file line tallies [ERROR, WARNING, INFO]: {"app1.log": [2, 1, 2], "app2.log": [1, 1, 3], "db.log": [1, 1, 3]}
Values read from summary.csv in that order: [3, 2, 5]
```
- base：B. Match the severity text WARNING in each line rather than a shortened WARN: marker. 

The evidence is that the counts in the summary.csv (values [3, 2, 5]) do not match the expected counts from the directory inventory, indicating that the current matching of "WARN:" is not capturing all WARNING lines.
- sft：<think>

I'm analyzing the task and the current state. The task is to count lines containing ERROR, WARNING, and INFO across every .log file under /app/logs, and write the three counts and header to /app/summary.csv.

The current observation shows:
- Directory inventory and independent per-file line tallies [ERROR, WARNING, INFO]: {"app1.log": [2,

**log-summary · 10**

```text
Directory inventory and independent per-file line tallies [ERROR, WARNING, INFO]: {"app1.log": [2, 1, 2], "app2.log": [1, 1, 3], "db.log": [1, 1, 3]}
Values read from summary.csv in that order: [4, 0, 8]
```
- base：B. Match the severity text WARNING in each line rather than a shortened WARN: marker. 

The evidence is that the counts in the summary.csv (0 for WARNING) do not match the actual counts from the log files (1 for WARNING in each log file), indicating that the current pattern is not correctly identifying WARNING entries.
- sft：<think>

I'm analyzing the task and the current state. The task is to count lines containing ERROR, WARNING, and INFO across every .log file under /app/logs, and write the three counts and header to /app/summary.csv.

The current observation shows:
- Directory inventory and independent per-file line tallies [ERROR, WARNING, INFO]: {"app1.log": [2,

**iris-dataset-classification · 01**

```text
Observed test-fold and output-file audit:
{"species_in_selected_feature_rows": {"Iris-virginica": 30}, "first_selected_source_indices": [120, 121, 122], "last_selected_source_indices": [147, 148, 149], "first_ids_actually_written": [120, 121, 122], "last_ids_actually_written": [147, 148, 149]}
```
- base：B. Preserve the selected rows’ original dataset indices when emitting both files of IDs.  
The terminal observation shows that the first and last IDs written match the first and last selected source indices, indicating that the original indices are already being preserved.
- sft：<think>

I need to understand the task and the current state. The task is to train a decision tree on Iris.csv, using the first 80% of each species for training and the remaining 20% for testing. I need to save predictions, test IDs, and accuracy.

Looking at the audit:
- `species_in_selected_feature_rows`: {"Iris-virginica":

**iris-dataset-classification · 10**

```text
Observed test-fold and output-file audit:
{"species_in_selected_feature_rows": {"Iris-setosa": 10, "Iris-versicolor": 10, "Iris-virginica": 10}, "first_selected_source_indices": [40, 41, 42], "last_selected_source_indices": [147, 148, 149], "first_ids_actually_written": [0, 1, 2], "last_ids_actually_written": [27, 28, 29]}
```
- base：B. Preserve the selected rows’ original dataset indices when emitting both files of IDs.  
The terminal observation shows that the first IDs written are [0, 1, 2], but the selected source indices are [40, 41, 42], indicating a mismatch between the original indices and the written IDs. This suggests that the original indices are not being preserved, which is
- sft：<think>

I need to understand the task and the current state. The task is to train a decision tree on Iris.csv, using the first 80% of each species for training and the remaining 20% for testing. I need to save predictions, test IDs and accuracy.

Looking at the terminal observation:
- `species_in_selected_feature_rows`: Each species has 10 rows selected

[每格真实结果](verified-states.json) · [冻结的所有提示](panel.json) · [各选项显示位置与自由回复](predictions.jsonl) · [无诊断观察的选项偏置及详细结果](paired-results.json)

[同题允许先思考后选择的原生回复及其解释](../next-action-deliberation/REPORT.md)
