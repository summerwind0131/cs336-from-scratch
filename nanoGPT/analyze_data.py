# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.9", "numpy>=2.0", "tiktoken>=0.8"]
# ///
"""Run `uv run analyze_data.py` to analyze local nanoGPT OpenWebText binaries.

Each document ends in GPT-2 EOT. Read the stream once in bounded chunks, then
reuse the length histogram and token counts for all subsequent figures.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from matplotlib import rcParams
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
EOT = 50256  # Ordinary GPT-2 token IDs are 0 through 50255.
LIMITS = np.array([256, 512, 1024, 2048, 4096])
PRESETS = {256: "16M", 512: "30M", 1024: "124M"}


@dataclass
class Split:
    lengths: np.ndarray  # unique document lengths, excluding EOT, in ascending order
    docs: np.ndarray  # number of documents at each length
    counts: np.ndarray  # counts by ordinary token ID

    @property
    def n(self):
        return int(self.docs.sum())

    @property
    def text(self):
        return int(self.counts.sum())

    @property
    def total(self):
        return self.n + self.text

    def percentile(self, q):
        # Nearest rank (inverse empirical CDF), without expanding the histogram.
        i = np.searchsorted(self.docs.cumsum(), np.ceil(q * self.n / 100))
        return int(self.lengths[i])

    def shares(self):
        groups = np.searchsorted(LIMITS, self.lengths)
        return np.stack(
            [
                np.bincount(groups, weights=w, minlength=len(LIMITS) + 1) / w.sum()
                for w in (self.docs, self.docs * self.lengths)
            ]
        )

    def boundary(self, windows):
        """Exact P(EOT in X) for train.py's randint(N - T), including the Y offset."""
        windows = np.asarray(windows)
        if np.any(windows < 1) or np.any(windows >= self.total):
            raise ValueError("Each window must fit in the file with one extra target token")
        # Each document of length d contributes max(d - T + 1, 0) EOT-free starts.
        # Its EOT supplies the final target even in the last document of the file.
        suffix_docs = np.append(self.docs[::-1].cumsum()[::-1], 0)
        suffix_tokens = np.append((self.docs * self.lengths)[::-1].cumsum()[::-1], 0)
        i = np.searchsorted(self.lengths, windows)
        free = suffix_tokens[i] - (windows - 1) * suffix_docs[i]
        return 1 - free / (self.total - windows)


def scan(path, chunk=2**21):
    """Count tokens and carry the last EOT position across chunk boundaries."""
    counts = np.zeros(2**16, dtype=np.int64)
    hist = np.zeros(1, dtype=np.int64)
    offset, last = 0, -1
    with path.open("rb") as stream:
        while (block := np.fromfile(stream, dtype="<u2", count=chunk)).size:
            counts += np.bincount(block, minlength=len(counts))
            ends = np.flatnonzero(block == EOT) + offset
            if ends.size:
                lengths = np.diff(ends, prepend=last) - 1
                values, freq = np.unique(lengths, return_counts=True)
                if values[-1] >= hist.size:
                    hist.resize(max(hist.size * 2, int(values[-1]) + 1))
                hist[values] += freq
                last = ends[-1]
            offset += block.size
    if not offset or offset * 2 != path.stat().st_size or last != offset - 1:
        raise ValueError(f"{path} must be a nonempty uint16 stream ending in EOT")
    if counts[EOT + 1 :].any() or counts[EOT] == offset:
        raise ValueError(f"{path} has invalid GPT-2 IDs or no text tokens")
    lengths = np.flatnonzero(hist)
    data = Split(lengths, hist[lengths], counts[:EOT])
    if data.total != offset or data.text != lengths @ data.docs:
        raise ValueError(f"Inconsistent document and token counts in {path}")
    return data


def load_data(folder, cache, refresh=False):
    files = [folder / f"{name}.bin" for name in ("train", "val")]

    def fingerprint():
        stats = [p.stat() for p in files]
        return np.array([[s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino] for s in stats])

    key = fingerprint()
    if cache.is_file() and not refresh:
        try:
            with np.load(cache, allow_pickle=False) as data:
                if np.array_equal(key, data["key"]):
                    print("Reusing cached counts", flush=True)
                    return {name: data[name] for name in data.files if name != "key"}
        except (OSError, ValueError, KeyError, BadZipFile, EOFError):
            print("Rebuilding unreadable cache")

    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    byte_sizes = np.array([len(enc.decode_single_token_bytes(i)) for i in range(EOT)])
    # A short passage around a verified validation boundary. The space before
    # 'starts' belongs to the first token. Keep the example independent of ranks.
    fragments = [" starts with hope.", "Competitive video gaming"]
    ids = enc.encode_ordinary(fragments[0]) + [EOT] + enc.encode_ordinary(fragments[1])
    sample = np.array(ids, dtype="<u2")
    prefix = np.fromfile(files[1], dtype="<u2", count=500_000)
    matches = [
        i for i in np.flatnonzero(prefix == ids[0]) if np.array_equal(prefix[i : i + len(ids)], sample)
    ]
    result = {
        "byte_sizes": byte_sizes,
        "sample": sample,
        "pieces": np.array([enc.decode([i]) for i in ids]),
        "start": np.array(matches[0] if matches else -1),
    }
    for path in files:
        print(f"Scanning {path.name} ...", flush=True)
        split = scan(path)
        result.update({f"{path.stem}_{k}": v for k, v in vars(split).items()})
        print(f"{split.n:,} documents / {split.total:,} tokens", flush=True)
    if not np.array_equal(fingerprint(), key):
        raise RuntimeError("Input changed during the scan. Please rerun.")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, key=key, **result)
    tmp.replace(cache)
    return result


def unpack(data, name):
    return Split(**{k.removeprefix(name + "_"): v for k, v in data.items() if k.startswith(name + "_")})


INK, MUTED, LINE = "#162C43", "#43596B", "#D8E1E8"
BLUE, TEAL, RUST = "#325F98", "#087D72", "#B6502B"


def setup_style():
    rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": LINE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.labelpad": 7,
            "axes.titlepad": 11,
            "axes.titleweight": "bold",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "grid.color": LINE,
            "grid.linewidth": 0.65,
            "pdf.fonttype": 42,
            "savefig.dpi": 320,
        }
    )


def figure(title, note, height=4.95):
    fig = Figure(figsize=(11, height))
    fig.text(0.035, 0.95, title, va="top", size=17, family="DejaVu Serif", weight="bold")
    fig.text(0.035, 0.86, note, va="top", size=10.8, color=MUTED)
    return fig


def panels(fig, left, right):
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.078, bottom=0.155, top=0.69, right=0.974, wspace=0.27)
    for ax, title in zip(axes, (left, right)):
        ax.set_title(title, loc="left", fontsize=11.5)
        ax.grid(axis="y")
    return axes


def overview(train, val, byte_sizes):
    def column(s):
        used = int(np.count_nonzero(s.counts))
        return [
            s.n,
            s.total,
            s.text,
            s.total * 2,
            int(s.counts @ byte_sizes),
            s.counts @ byte_sizes / s.text,
            used,
            used / EOT,
            s.text / s.n,
            *(s.percentile(q) for q in (50, 90, 95, 99)),
            int(s.lengths[-1]),
        ]

    metrics = [
        "Documents",
        "Tokens including EOT",
        "Text tokens",
        "Binary size (bytes)",
        "Source text (UTF-8 bytes)",
        "UTF-8 bytes per text token",
        "Distinct text token IDs",
        "Vocabulary coverage",
        "Mean length",
        "Median length",
        "90th percentile",
        "95th percentile",
        "99th percentile",
        "Maximum length",
    ]
    rows = list(zip(metrics, column(train), column(val)))
    fig = Figure(figsize=(8.7, 6.2))
    fig.text(0.04, 0.93, "OpenWebText corpus statistics", family="DejaVu Serif", weight="bold", size=16)
    ax = fig.add_axes([0.04, 0.123, 0.92, 0.76])
    ax.set(xlim=(0, 1), ylim=(len(rows) + 1, 0))
    ax.axis("off")
    ax.hlines([0, 1, len(rows) + 1], 0, 1, colors=INK, linewidths=[1.7, 0.8, 1.7])
    for i, row in enumerate([("Measure", "Training", "Validation"), *rows]):
        for j, (x, value) in enumerate(zip((0.01, 0.705, 0.99), row)):
            fmt = ".2%" if row[0] == "Vocabulary coverage" else ",.2f"
            label = value if isinstance(value, str) else format(value, "," if isinstance(value, int) else fmt)
            ax.text(
                x,
                i + 0.5,
                label,
                va="center",
                ha="right" if j else "left",
                weight="bold" if i == 0 else "normal",
                size=10.6,
            )
    fig.text(
        0.04,
        0.065,
        "Lengths count GPT-2 tokens per document, excluding the end-of-text marker (EOT).",
        color=MUTED,
    )
    fig.text(
        0.04,
        0.032,
        "Vocabulary coverage uses 50,256 ordinary token IDs. Binary files store one uint16 per token.",
        color=MUTED,
    )
    return fig, rows


def sequence(data):
    ids, pieces = data["sample"], data["pieces"]
    start = int(data["start"])
    origin = f"Validation stream at offset {start:,}" if start >= 0 else "Illustrative token stream"
    fragments = "".join(pieces).split("<|endoftext|>")
    chars = sum(map(len, fragments))
    words = sum(len(t.split()) for t in fragments)
    nbytes = sum(len(t.encode()) for t in fragments)
    fig = figure(
        "From text to next-token targets",
        f"{origin}    /    GPT-2 BPE    /    {chars} characters, {words} words, {len(ids) - 1} text tokens    /    {nbytes / (len(ids) - 1):.2f} bytes per text token",
    )
    ax = fig.add_axes([0.035, 0.02, 0.93, 0.78])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0, 0.91, "Text", weight="bold")
    ax.text(0.13, 0.91, "A     …" + fragments[0], color=BLUE, size=12, weight="bold")
    ax.text(0.616, 0.91, "B     " + fragments[1] + " …", color=TEAL, size=12, weight="bold")
    colors = [(BLUE, "#E4EDF8")] * 4 + [(RUST, "#FAE9DF")] + [(TEAL, "#DDF2EC")] * 4
    for y, name, indices in [
        (0.74, "Stream", range(9)),
        (0.39, "Input X", range(8)),
        (0.205, "Target Y", range(1, 9)),
    ]:
        ax.text(0, y, name, va="center", weight="bold")
        for j, k in enumerate(indices):
            x = 0.13 + j * 0.097
            fg, bg = colors[k]
            ax.add_patch(Rectangle((x, y - 0.074), 0.092, 0.148, color=bg, lw=0))
            label = "EOT" if ids[k] == EOT else pieces[k].replace(" ", "·")
            ax.text(
                x + 0.046,
                y,
                label,
                color=fg,
                family="DejaVu Sans Mono",
                ha="center",
                va="center",
                size=11,
                weight="bold",
            )
            if name == "Stream":
                ax.text(x + 0.046, 0.61, str(ids[k]), ha="center", va="center", color=MUTED)
    ax.text(0, 0.61, "Token ID", va="center", color=MUTED)
    ax.axhline(0.53, color=LINE, lw=0.9)
    ax.text(0.952, 0.30, "+1 token", ha="center", color=MUTED, size=10)
    ax.text(
        0,
        0.023,
        "A middle dot marks a space. EOT separates documents. Each target is the next token after the input above it.",
        size=10,
        color=MUTED,
    )
    return fig


def length_plot(train, val):
    shares = train.shares()
    docs, tokens = shares[:, 3:].sum(axis=1)
    fig = figure(
        "Document length and share of training text",
        f"Documents longer than 1,024 tokens account for {docs:.2%} of training documents and {tokens:.2%} of text tokens.",
    )
    ax, bx = panels(fig, "(a)  Length distribution by split", "(b)  Training corpus by length")
    # Equal bin widths in log2(length). Empty documents, if any, fall in bin 1.
    low = np.floor(np.log2(max(1, min(train.lengths[0], val.lengths[0]))))
    high = max(train.lengths[-1], val.lengths[-1])
    edges = 2.0 ** np.arange(low, np.log2(high) + 0.26, 0.25)
    hist = []
    for s in (train, val):
        counts, _ = np.histogram(np.maximum(s.lengths, 1), edges, weights=s.docs)
        hist.append(counts / s.n)
    ax.stairs(hist[0], edges, color=BLUE, fill=True, alpha=0.19)
    ax.stairs(hist[0], edges, color=BLUE, lw=1.7, label="Training")
    ax.stairs(hist[1], edges, color=TEAL, lw=1.5, ls=(0, (3, 1)), label="Validation")
    ax.set_xscale("log", base=2)
    ax.set(
        xlabel="Text tokens per document (log scale)",
        ylabel="Share of documents",
        ylim=(0, max(np.max(hist) * 1.27, 0.01)),
        xlim=(edges[0], edges[-1]),
    )
    ticks = [128, 512, 2048, 8192, 32768, 131072]
    ax.set_xticks(ticks, [f"{x:,}" for x in ticks])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for x, color, style in [
        (train.percentile(50), BLUE, ":"),
        (1024, RUST, "--"),
        (train.text / train.n, TEAL, ":"),
    ]:
        ax.axvline(x, color=color, lw=1.2, ls=style)
    ax.legend(loc="upper right")
    for y, label, color in [
        (0.63, f"Train median   {train.percentile(50):,}", BLUE),
        (0.54, f"Train mean   {train.text / train.n:,.0f}", TEAL),
        (0.45, "Window   1,024", RUST),
    ]:
        ax.text(0.96, y, label, transform=ax.transAxes, ha="right", color=color, size=9.6)

    groups = np.arange(6)
    for offset, y, color, label in zip((-0.192, 0.192), shares, (BLUE, TEAL), ("Documents", "Text tokens")):
        bars = bx.bar(groups + offset, y, 0.36, color=color, label=label)
        bx.bar_label(bars, labels=[f"{p * 100:.1f}" for p in y], padding=3, size=8.3, color=color)
    bx.set_xticks(
        groups, ["≤256", "257–\n512", "513–\n1,024", "1,025–\n2,048", "2,049–\n4,096", ">4,096"], fontsize=9
    )
    bx.set(xlabel="Text tokens per document", ylim=(0, max(shares.max() * 1.33, 0.42)))
    bx.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bx.axvline(2.5, ymax=0.845, ls="--", color=RUST, lw=1.2)
    bx.legend(loc="upper center", ncol=2, frameon=True, edgecolor="none", framealpha=1)
    return fig, zip(edges[:-1], edges[1:], *hist)


def frequency_plot(train):
    ordered = np.sort(train.counts[train.counts > 0])[::-1]
    ranks = np.arange(1, len(ordered) + 1)
    cumulative = ordered.cumsum() / train.text
    k = min(1000, len(ordered))
    fig = figure(
        "Token frequency and cumulative coverage",
        f"The {k:,} most frequent token IDs contribute {cumulative[k - 1]:.2%} of the training text. "
        "Counts exclude EOT.",
    )
    ax, bx = panels(fig, "(a)  Frequency by rank", "(b)  Share of text covered by the top k IDs")
    ax.loglog(ranks, ordered, color=BLUE, lw=2, label="Training counts")
    # Discrete Zipf with exponent 1, normalized over the observed vocabulary.
    reference = 1 / ranks
    ax.loglog(
        ranks,
        train.text * reference / reference.sum(),
        color=RUST,
        ls="--",
        lw=1.6,
        label="Zipf reference (1/r)",
    )
    ax.set(xlabel="Frequency rank r", ylabel="Occurrences")
    ax.legend(loc="lower left")
    bx.semilogx(ranks, cumulative, color=TEAL, lw=2.3)
    bx.fill_between(ranks, cumulative, color=TEAL, alpha=0.07)
    for k in (100, 1000, 10000):
        if k > len(ordered):
            continue
        p = cumulative[k - 1]
        bx.vlines(k, 0, p, ls=":", color=TEAL)
        bx.plot(k, p, "o", color=TEAL, mec="white", ms=7)
        bx.annotate(
            f"{k:,}   {p:.2%}",
            (k, p),
            xytext=(-7, 7),
            textcoords="offset points",
            ha="right",
            size=9.8,
            color=TEAL,
            weight="bold",
        )
    bx.set(xlabel="Number of most frequent token IDs (k)", ylim=(0, 1.04))
    bx.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for chart in (ax, bx):
        chart.set_xlim(1, max(2, len(ranks)))
    return fig


def boundary_plot(train, val):
    largest = min(4096, train.total - 1, val.total - 1)
    windows = np.arange(min(128, largest), largest + 1)
    prob, check = train.boundary(windows), val.boundary(windows)
    fig = figure(
        "Document boundaries in random input windows",
        "Probability that X contains at least one EOT, counting every allowed start position once.",
    )
    ax = fig.add_axes([0.082, 0.168, 0.88, 0.585])
    ax.grid(axis="y")
    ax.set_xscale("log", base=2)
    ax.plot(windows, prob, lw=2.35, color=BLUE, label="Training")
    ax.plot(windows, check, lw=1.7, color=TEAL, ls=(0, (4, 2)), label="Validation")
    for width, model in PRESETS.items():
        if width > largest:
            continue
        y = prob[width - windows[0]]
        ax.vlines(width, 0, y, color=BLUE, lw=1.1, ls=":")
        ax.plot(width, y, "o", color=BLUE, mec="white", ms=8)
        ax.annotate(
            f"{model}    {y:.2%}",
            (width, y),
            xytext=(9, -17),
            textcoords="offset points",
            color=BLUE,
            weight="bold",
        )
    ax.legend(loc="upper left")
    ax.set(ylim=(0, 1), ylabel="Windows with EOT", xlabel="Input length in tokens (log scale)")
    ticks = [v for v in [128, *LIMITS] if v <= largest]
    ax.set_xticks(ticks, [f"{x:,}" for x in ticks])
    ax.set_xlim(windows[0] * 0.98, largest * 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.text(
        0.082,
        0.022,
        "A marker at the edge also counts. A window containing EOT may contain text from only one document.",
        size=9.5,
        color=MUTED,
    )
    return fig, zip(windows, prob, check)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(folder / f"{name}.png")


def write_analysis(out, train, val, data):
    above, weight = train.shares()[:, 3:].sum(axis=1)
    top = np.sort(train.counts)[::-1].cumsum() / train.text
    raw = (train.counts + val.counts) @ data["byte_sizes"]
    stored = (train.total + val.total) * 2
    total = train.n + val.n
    used = int(np.count_nonzero(train.counts))
    val_only = np.count_nonzero((val.counts > 0) & (train.counts == 0))
    presets = [
        f"| {m} | {w:,} | {train.boundary(w):.2%} | {val.boundary(w):.2%} |"
        for w, m in PRESETS.items()
        if w < min(train.total, val.total)
    ]
    report = f"""# OpenWebText 预处理与采样分析

训练集中，长度超过 1,024 个 token 的文档占 **{above:.2%}**，却贡献了 **{weight:.2%}** 的正文 token。
nanoGPT 在拼接后的序列上按位置均匀抽取窗口起点，因此长文档对训练文本的贡献远高于其篇数占比。

## 语料规模

两个文件包含 {total:,} 篇文档，共 {train.total + val.total:,} 个 token，含每篇末尾的一个 EOT（ID 50256）。
按 GPT-2 词表将各 token 的字节长度乘以出现次数，正文共 {raw:,} 个 UTF-8 字节。
两个 uint16 文件共 {stored:,} 字节，相当于原始正文的 {stored / raw:.2%}。这里比较的是编码前后的字节数，不含 Parquet 容器和压缩开销。

![训练集与验证集统计](table_1_summary.png)

## 1. 文本如何变成训练样本

图中两段文本经 GPT-2 BPE 编码后共得到 8 个正文 token。Competitive 拆成了 Comp 和 etitive。
在两段之间插入 EOT 后，共有 9 个位置。取前 8 个作为 X，后 8 个作为 Y，每列对应一次下一个 token 预测。
在这个例子里，句号的目标是 EOT，EOT 的目标是下一篇的首个 token。

![分词、文档拼接与目标移位](fig_1_tokenization.png)

## 2. 多数文档较短，训练文本主要来自长文档

训练集和验证集的长度中位数分别为 {train.percentile(50):,} 和 {val.percentile(50):,}，第 95 百分位数分别为 {train.percentile(95):,} 和 {val.percentile(95):,}。
两组长度分布的主体相近。验证集只有 {val.n:,} 篇文档，尾部比例更易波动。长度相近不能证明两组的主题相同或不存在重复。
训练集中，超过 4,096 个 token 的文档仅占 {train.shares()[0, -1]:.2%}，贡献了 {train.shares()[1, -1]:.2%} 的正文。
1,024 是 124M 配置一次读取的上下文长度，预处理保留了更长文档的后续内容。

![对数长度直方图与各长度段的文档及正文占比](fig_2_lengths.png)

## 3. 词表覆盖与词频集中度

训练集使用 GPT-2 的 {EOT:,} 个普通 token ID 中的 {used:,} 个。验证集有 {val_only:,} 个普通 ID 未在训练集中出现。
按出现次数排序，前 100、1,000 和 10,000 个 ID 分别覆盖 {top[99]:.2%}、{top[999]:.2%} 和 {top[9999]:.2%} 的训练正文。
虚线按频率与排名成反比绘制，总频数与实测值相同。曲线尾部偏离这条参考线，不能据此断言严格服从 Zipf 定律。

![词频排名和累计覆盖率](fig_3_frequency.png)

## 4. 窗口越长，越常遇到文档边界

| 模型配置 | 输入长度 | 训练集含 EOT 的概率 | 验证集含 EOT 的概率 |
|---|---:|---:|---:|
{chr(10).join(presets)}

窗口包含 EOT 时，这个标记有可能位于首尾。因此含 EOT 的概率不能直接解释为读到两篇正文的概率，也无法单独说明跨文档注意力对模型性能的影响。
三个模型标签仅对应各自的输入长度，概率由数据和采样方式决定。

![从 128 到 4096 个 token 的窗口中出现 EOT 的概率](fig_4_boundaries.png)

## 统计方法与复现

- 所有结果均来自本地 `train.bin` 和 `val.bin`，全量统计。长度、词频和词表覆盖率排除 EOT。分位数采用经验分布的逆函数。
- 直方图按 log₂ 长度等宽分桶，每翻一倍划分为四个区间。分组柱图的文档占比按篇数计算，正文占比按 token 数计算。
- 按 [train.py](../train.py) 的 get_batch 实现，总长 N 包含 EOT。长度为 T 的输入要给 Y 留出一个位置，共有 N − T 个等概率起点。正文长度为 d 的文档提供 max(d − T + 1, 0) 个不含 EOT 的窗口。将这些数量求和，除以 N − T 后取补集，得到图 4 的概率。
- 在 nanoGPT 目录运行 `uv run analyze_data.py`。脚本使用独立依赖，首次运行可能下载依赖和 GPT-2 词表。输入文件信息未变化时复用统计缓存。使用 `--refresh` 强制重新扫描。
- [统计表](data/summary.csv) · [长度直方图](data/length_histogram.csv) · [分组占比](data/length_shares.csv) · [词频](data/token_counts.csv) · [窗口概率](data/boundary_probability.csv)
"""
    (out / "README.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/openwebtext")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--refresh", action="store_true", help="Ignore saved counts and rescan both binaries")
    args = parser.parse_args()
    out = args.out
    data = load_data(args.data_dir, out / ".cache/stats-v1.npz", args.refresh)
    train, val = unpack(data, "train"), unpack(data, "val")
    setup_style()
    csv_dir = out / "data"
    csv_dir.mkdir(exist_ok=True, parents=True)
    table, rows = overview(train, val, data["byte_sizes"])
    save(table, out, "table_1_summary")
    write_csv(csv_dir / "summary.csv", ["metric", "train", "val"], rows)
    save(sequence(data), out, "fig_1_tokenization")
    lengths, hist = length_plot(train, val)
    save(lengths, out, "fig_2_lengths")
    write_csv(csv_dir / "length_histogram.csv", ["start", "end", "train_share", "val_share"], hist)
    write_csv(
        csv_dir / "length_shares.csv",
        ["min_tokens", "max_tokens", "doc_share", "text_token_share"],
        zip([0, *(LIMITS + 1)], [*LIMITS, None], *train.shares()),
    )
    save(frequency_plot(train), out, "fig_3_frequency")
    write_csv(
        csv_dir / "token_counts.csv",
        ["token_id", "utf8_bytes", "train_count", "val_count"],
        zip(range(EOT), data["byte_sizes"], train.counts, val.counts),
    )
    boundary, probabilities = boundary_plot(train, val)
    save(boundary, out, "fig_4_boundaries")
    write_csv(
        csv_dir / "boundary_probability.csv",
        ["window", "train_probability", "val_probability"],
        probabilities,
    )
    write_analysis(out, train, val, data)
    print(f"Wrote figures and source tables to {out}")


if __name__ == "__main__":
    main()
