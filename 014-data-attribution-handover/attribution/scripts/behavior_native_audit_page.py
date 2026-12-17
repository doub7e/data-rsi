"""Render native parser attribution evidence as a local, offline review page."""
import argparse
from collections import defaultdict
from fractions import Fraction
from html import escape
import json
import math
from pathlib import Path
from string import Template
from tempfile import NamedTemporaryFile


TEMPLATE = Path(__file__).parent / "templates" / "behavior_native_audit.html"
OUTCOMES = {
    "repeated_rejection": "再次被拒",
    "recovered": "恢复",
    "truncated": "达到长度上限",
    "unresolved": "未判定",
    "parser_rejected": "被拒",
    "accepted_warning": "带警告接受",
    "accepted_clean": "直接接受",
}


def esc(value):
    return escape(str(value), quote=True)


def score(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        return "未计算"
    return f'<span title="{esc(repr(value))}">{value:+.6f}</span>'


def payload(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, indent=2)
    return str(value) if value is not None else ""


def text_block(value):
    return f'<pre><code>{esc(payload(value)).replace(chr(13), "&#13;")}</code></pre>'


def optional_details(label, value, *, expanded=False):
    if value is None:
        return ""
    opened = " open" if expanded else ""
    return f'<details{opened}><summary>{esc(label)}</summary>{text_block(value)}</details>'


def origin(source):
    if not source:
        return ""
    if isinstance(source, str):
        return f'<p class="origin"><code>{esc(source)}</code></p>'
    path, digest = source.get("path"), source.get("sha256")
    return (
        f'<p class="origin"><code>{esc(path or "未提供路径")}</code>'
        + (f'<code class="digest">SHA-256 {esc(digest)}</code>' if digest else "")
        + '</p>'
    )


def message_log(messages, target_index=None):
    rows = []
    role_labels = {"system": "系统", "user": "用户或工具反馈", "assistant": "助手", "tool": "工具"}
    for i, item in enumerate(messages or []):
        role = item.get("role", "")
        label = role_labels.get(role, role)
        if i == target_index:
            label = "当前训练目标 · " + label
        rows.append(optional_details(f"消息 {i} · {label}", item.get("content")))
    return "".join(rows)


def list_table(headers, rows):
    headings = "".join(f"<th scope=\"col\">{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="table-shell"><table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>'


def benchmark_contexts(replies):
    contexts = defaultdict(list)
    for reply in replies:
        contexts[(reply.get("task", ""), reply["context_id"])].append(reply)
    return contexts


def render_original(original):
    if not original:
        return ""
    info = original.get("response") or {}
    reply = optional_details("原 rollout 的可见回复", info.get("content"))
    reply += optional_details("原 rollout 的思考字段", info.get("reasoning"))
    reply += origin(original)
    observation = original.get("following_observation")
    if observation is not None:
        val = observation.get("content") if isinstance(observation, dict) else observation
        reply += optional_details("原 rollout 紧接的真实工具反馈", val)
        if isinstance(observation, dict):
            reply += origin(observation)
    return f'<div class="record-group"><h4>原始 rollout</h4>{reply}</div>'


def render_replies(replies):
    context_list = benchmark_contexts(replies)
    reply_anchors = {}
    nav = []
    sections = []
    for group_index, ((task, cid), rows) in enumerate(context_list.items(), 1):
        group_anchor = f"context-{group_index}"
        failure = sum(r.get("outcome") == "repeated_rejection" for r in rows)
        recovery = sum(r.get("outcome") == "recovered" for r in rows)
        nav.append(f'<a href="#{group_anchor}">{esc(task or cid)} <span>{failure} / {recovery}</span></a>')
        reply_cards = []
        for reply_index, row in enumerate(rows, 1):
            rid = row["id"]
            anchor = f"reply-{group_index}-{reply_index}"
            reply_anchors[rid] = anchor
            value = OUTCOMES.get(row.get("outcome"), row.get("outcome") or "未判定")
            tone = {"repeated_rejection": "failure", "recovered": "recovery"}.get(row.get("outcome"), "")
            structure = optional_details("原始生成文本 · 直接从 completion token 解码", row.get("raw_completion"), expanded=True)
            structure += optional_details("工具解析所见 · API content", row.get("content"))
            structure += optional_details("API reasoning 字段", row.get("reasoning"))
            structure += optional_details("原始生成 token ID", row.get("completion_token_ids"))
            result = row.get("parser_feedback")
            if result is not None:
                structure = optional_details("原版 Harbor 离线重放结果", result, expanded=True) + structure
            weight = row.get("weight")
            stats = f"Query 权重 {score(weight)}" if weight is not None else ""
            reply_cards.append(
                f'<details id="{anchor}" class="reply" data-benchmark-reply>'
                f'<summary><span class="label {tone}">{esc(value)}</span><code>{esc(rid)}</code>'
                f'<span class="quiet">{stats}</span></summary>'
                f'<div class="reply-body">{origin(row.get("source"))}{structure}</div></details>'
            )
        prompt = next((r.get("prompt") for r in rows if r.get("prompt")), None)
        original = next((r.get("original") for r in rows if r.get("original")), None)
        prompt_html = message_log(prompt) if isinstance(prompt, list) else text_block(prompt) if prompt else ""
        prompt_html = f'<details><summary>完整 API 请求历史</summary>{prompt_html}</details>' if prompt_html else ""
        sections.append(
            f'<section id="{group_anchor}" class="card context">'
            f'<header><div><h3>{esc(task or cid)}</h3><code class="quiet">{esc(cid)}</code></div>'
            f'<div class="context-metrics"><span class="label failure">再次被拒 {failure}</span>'
            f'<span class="label recovery">恢复 {recovery}</span></div></header>'
            f'{prompt_html}{render_original(original)}<div class="reply-list">{"".join(reply_cards)}</div></section>'
        )
    return "".join(nav), "".join(sections), reply_anchors



def query_groups(replies):
    rows = []
    for group, ((task, context), replies_in_group) in enumerate(benchmark_contexts(replies).items(), 1):
        failure = [r["weight"] for r in replies_in_group if r["weight"] > 0]
        recovery = [r["weight"] for r in replies_in_group if r["weight"] < 0]

        def weights(values):
            rendered = sorted({Fraction(v).limit_denominator(100000) for v in values})
            return "、".join(("+" if x > 0 else "−") + str(abs(x)) for x in rendered)

        rows.append([
            f'<a href="#context-{group}">{esc(task)}<br><code>{esc(context)}</code></a>',
            len(failure), len(recovery), esc(weights(failure)), esc(weights(recovery)),
        ])
    return list_table(("真实前缀", "再次被拒", "恢复", "每条被拒权重", "每条恢复权重"), rows)


def task_breakdown(items):
    if not items:
        return ""
    records = []
    for item in items:
        records.append([esc(item["task"]), score(item.get("failure_score")),
                        score(item.get("recovery_score")), score(item.get("score")),
                        score(item.get("weighted_contribution"))])
    return "<details><summary>按任务拆分</summary>" + list_table(
        ("任务", "再次被拒", "恢复", "该任务内差值", "对总分的贡献"), records
    ) + "</details>"


def reply_breakdown(items, anchors, reply_lookup):
    if not items:
        return ""
    rows = []
    for item in items:
        identifier = item["id"]
        anchor = anchors.get(identifier)
        benchmark_link = f'<a href="#{anchor}">{esc(identifier)}</a>' if anchor else esc(identifier)
        info = reply_lookup.get(identifier, {})
        kind = info.get("outcome")
        rows.append([benchmark_link, esc(OUTCOMES.get(kind, kind or "")),
                     score(info.get("weight")), score(item.get("score")),
                     score(item.get("weighted_contribution"))])
    return "<details><summary>逐 benchmark 回复得分</summary>" + list_table(
        ("回复", "解析结果", "Query 权重", "对此 turn 的分数", "对总分的贡献"), rows
    ) + "</details>"


def render_sample(sample, anchors, reply_lookup):
    turn = int(sample["turn"])
    ranks = {"exact": int(sample.get("exact_rank", sample["rank"])),
             "rank128": int(sample["rank128_rank"]) if sample.get("rank128_rank") is not None else None}
    task = sample.get("task_title") or sample.get("task") or "训练轨迹"
    source_row = sample.get("published_row")
    index = sample.get("message_index")
    rank128 = ranks["rank128"]
    def feedback_title(label, field):
        status = sample.get(field)
        return label + " · " + OUTCOMES.get(status, status) if status else label

    sample_record = optional_details(feedback_title("上一条真实反馈", "previous_status"), sample.get("previous"))
    sample_record += optional_details("实际训练目标", sample.get("target"), expanded=True)
    sample_record += optional_details(feedback_title("下一条真实反馈", "following_status"), sample.get("following"))
    messages = sample.get("conversations") or []
    all_messages = message_log(messages, target_index=index)
    total_messages = sample.get("trajectory_message_count", len(messages))
    history_title = ("训练上下文至相邻反馈" if len(messages) < total_messages else "完整训练对话")
    log = (f'<details class="history"><summary>{history_title} · {len(messages)}/{total_messages} 条消息</summary>'
           f'{all_messages}</details>' if all_messages else "")
    card_info = " · ".join(f"{label} {value}" for label, value in (
        ("Turn", turn), ("源行", source_row), ("目标消息", index)) if value is not None)
    base_score = sample.get("score")
    mode_side_cells = []
    for mode in ("exact", "rank128"):
        approximate = mode == "rank128"
        direct = sample.get("rank128_score") if approximate else base_score
        pos = sample.get("rank128_failure_score") if approximate else sample.get("failure_score")
        neg = sample.get("rank128_recovery_score") if approximate else sample.get("recovery_score")
        mode_side_cells.append(
            f'<div class="score-grid" data-score-mode="{mode}"{" hidden" if approximate else ""}>'
            f'<div><span>再次被拒侧</span>{score(pos)}</div><div><span>恢复侧</span>{score(neg)}</div>'
            f'<div class="total"><span>差值</span>{score(direct)}</div></div>'
        )
    boxed_score = [task_breakdown(sample.get("task_scores")) + reply_breakdown(sample.get("reply_scores"), anchors, reply_lookup),
                   task_breakdown(sample.get("rank128_task_scores")) + reply_breakdown(sample.get("rank128_reply_scores"), anchors, reply_lookup)]
    mode_breakdowns = "".join(f'<div data-score-mode="{mode}"{" hidden" if mode=="rank128" else ""}>{html}</div>'
                              for mode, html in zip(("exact", "rank128"), boxed_score) if html)
    return (
        f'<article id="turn-{turn}" class="card candidate" data-candidate '
        f'data-exact="{ranks["exact"]}" data-rank128="{rank128 if rank128 is not None else ""}">'
        f'<header><span class="rank" data-rank-label>#{ranks["exact"]}</span>'
        f'<div><h3>{esc(task)}</h3><p class="quiet">{esc(card_info)}</p></div>'
        f'<a class="permalink" href="#turn-{turn}" aria-label="链接到这条训练样本">#</a></header>'
        f'<p class="ranks-note">精确曲率第 {ranks["exact"]} · Rank 128 第 {rank128 if rank128 is not None else "—"}</p>'
        f'{"".join(mode_side_cells)}<div class="sample-body">{sample_record}{log}{mode_breakdowns}{origin(sample.get("source"))}</div></article>'
    )


def render_top_table(samples):
    rows = []
    for s in sorted(samples, key=lambda x: int(x.get("exact_rank", x["rank"]))):
        r128 = s.get("rank128_rank")
        rows.append([esc(s.get("exact_rank", s["rank"])), esc(r128 if r128 is not None else "—"),
                     f'<a href="#turn-{int(s["turn"])}">Turn {esc(s["turn"])}</a>',
                     score(s.get("score")), score(s.get("rank128_score"))])
    return list_table(("精确曲率原始排名", "Rank 128 原始排名", "训练 turn", "精确曲率得分", "Rank 128 得分"), rows)


def render(data):
    summary = data["summary"]
    samples = data["samples"]
    replies = data["replies"]
    if not samples or not replies:
        raise ValueError("An audit page requires scored training candidates and benchmark replies")
    context_links, benchmark_html, anchors = render_replies(replies)
    reply_lookup = {r["id"]: r for r in replies}
    ids = [int(s["turn"]) for s in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated turn in audit")
    for key in ("exact_rank", "rank128_rank"):
        ranks = [s[key] for s in samples if s.get(key) is not None]
        if len(set(ranks)) != len(ranks):
            raise ValueError(f"Repeated original {key} in audit")
    samples = sorted(samples, key=lambda s: int(s.get("exact_rank", s["rank"])))
    max_ranks = summary.get("top_k")
    if max_ranks is None:
        # If providing the union of both heads, a secondary rank can be outside the displayed head.
        covered = []
        for field in ("exact_rank", "rank128_rank"):
            seen = {s.get(field, s["rank"] if field == "exact_rank" else None) for s in samples}
            covered.append(next((k - 1 for k in range(1, len(samples) + 2) if k not in seen), 0))
        max_ranks = min(covered) if covered[1] else covered[0]
    if type(max_ranks) is not int or max_ranks < 1:
        raise ValueError("Missing raw rank head")
    expected = set(range(1, max_ranks + 1))
    for key in ("exact_rank", "rank128_rank"):
        if not expected <= {s.get(key, s["rank"] if key == "exact_rank" else None) for s in samples}:
            raise ValueError(f"Missing original ranks 1 through {max_ranks} in {key}")
    head_html = "".join(render_sample(s, anchors, reply_lookup) for s in samples)
    failure_count = sum(r.get("outcome") == "repeated_rejection" for r in replies)
    recovery_count = sum(r.get("outcome") == "recovered" for r in replies)
    for field, count in (("failure_count", failure_count), ("recovery_count", recovery_count)):
        if summary.get(field, count) != count:
            raise ValueError(f"{field} differs from benchmark evidence")
    info = {"title": esc(summary.get("query_label") or "解析错误后再次被拒或恢复"),
            "corpus": esc(f'{int(summary["corpus_size"]):,}'),
            "failure_count": esc(failure_count), "recovery_count": esc(recovery_count),
            "top_k": esc(max_ranks), "sample_count": esc(len(samples)),
            "context_count": esc(len(benchmark_contexts(replies))),
            "conditioning": esc(summary.get("conditioning") or ""),
            "chronology": esc(summary.get("chronology") or ""),
            "rank_table": render_top_table(samples), "candidate_cards": head_html,
            "query_groups": query_groups(replies),
            "context_links": context_links, "benchmarks": benchmark_html}
    return Template(TEMPLATE.read_text(encoding="utf-8")).substitute(info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?",
                        default=Path("runs/behavior-native-parser-attribution/audit-evidence.json"))
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    output = args.output or args.input.with_name("REVIEW.html")
    html = render(json.loads(args.input.read_text(encoding="utf-8")))
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as draft:
        draft.write(html)
    Path(draft.name).replace(output)
    print(f"{output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

