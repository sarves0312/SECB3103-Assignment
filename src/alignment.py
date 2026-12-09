import math

MATCH_SCORE = 2
MISMATCH_SCORE = -1
GAP_SCORE = -2
MAX_ENTROPY = math.log2(20)


def needleman_wunsch(seq1: str, seq2: str, match: int = MATCH_SCORE, mismatch: int = MISMATCH_SCORE, gap: int = GAP_SCORE):
    n, m = len(seq1), len(seq2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    trace = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i * gap
        trace[i][0] = "U"
    for j in range(1, m + 1):
        dp[0][j] = j * gap
        trace[0][j] = "L"

    for i in range(1, n + 1):
        c1 = seq1[i - 1]
        for j in range(1, m + 1):
            c2 = seq2[j - 1]
            diag = dp[i - 1][j - 1] + (match if c1 == c2 else mismatch)
            up = dp[i - 1][j] + gap
            left = dp[i][j - 1] + gap

            best = max(diag, up, left)
            dp[i][j] = best
            if best == diag:
                trace[i][j] = "D"
            elif best == up:
                trace[i][j] = "U"
            else:
                trace[i][j] = "L"

    aligned1, aligned2 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        move = trace[i][j]
        if move == "D":
            aligned1.append(seq1[i - 1])
            aligned2.append(seq2[j - 1])
            i -= 1
            j -= 1
        elif move == "U":
            aligned1.append(seq1[i - 1])
            aligned2.append("-")
            i -= 1
        else:
            aligned1.append("-")
            aligned2.append(seq2[j - 1])
            j -= 1

    return "".join(reversed(aligned1)), "".join(reversed(aligned2)), dp[n][m]


def build_msa(sequences: list[str]) -> list[str]:
    if not sequences:
        return []
    if len(sequences) == 1:
        return list(sequences)

    k = len(sequences)
    pair_scores = [[0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i + 1, k):
            _, _, score = needleman_wunsch(sequences[i], sequences[j])
            pair_scores[i][j] = score
            pair_scores[j][i] = score

    center_idx = max(range(k), key=lambda idx: sum(pair_scores[idx]))
    center_seq = sequences[center_idx]

    # Pairwise alignments against center: (aligned_center, aligned_other)
    pairwise = {}
    for idx in range(k):
        if idx == center_idx:
            continue
        a_center, a_other, _ = needleman_wunsch(center_seq, sequences[idx])
        pairwise[idx] = (a_center, a_other)

    # Build unified center backbone by inserting gaps wherever any pairwise alignment added a gap to center
    center_cols = list(center_seq)
    for idx, (a_center, _) in pairwise.items():
        # Merge a_center into current center_cols
        merged_center = []
        p_i, c_i = 0, 0
        while p_i < len(a_center) or c_i < len(center_cols):
            p_ch = a_center[p_i] if p_i < len(a_center) else None
            c_ch = center_cols[c_i] if c_i < len(center_cols) else None
            if p_ch == "-" and c_ch != "-":
                merged_center.append("-")
                p_i += 1
            elif c_ch == "-" and p_ch != "-":
                merged_center.append("-")
                c_i += 1
            else:
                merged_center.append(c_ch if c_ch is not None else p_ch)
                p_i += 1
                c_i += 1
        center_cols = merged_center

    msa_rows = []
    for idx in range(k):
        if idx == center_idx:
            msa_rows.append("".join(center_cols))
            continue
        a_center, a_other = pairwise[idx]
        expanded_other = []
        p_i = 0
        for c_ch in center_cols:
            if p_i < len(a_center) and a_center[p_i] == c_ch:
                expanded_other.append(a_other[p_i])
                p_i += 1
            elif c_ch == "-":
                expanded_other.append("-")
            else:
                expanded_other.append("-")
        msa_rows.append("".join(expanded_other))

    return msa_rows


def sp_score(alignment: list[str]) -> int:
    if not alignment:
        return 0
    num_seqs = len(alignment)
    seq_len = len(alignment[0])
    total = 0

    for col in range(seq_len):
        for i in range(num_seqs):
            for j in range(i + 1, num_seqs):
                a = alignment[i][col]
                b = alignment[j][col]
                if a == "-" and b == "-":
                    total += 0
                elif a == "-" or b == "-":
                    total += GAP_SCORE
                elif a == b:
                    total += MATCH_SCORE
                else:
                    total += MISMATCH_SCORE
    return total


def column_entropy(column) -> float:
    residues = [res for res in column if res != "-"]
    if not residues:
        return 0.0
    n = len(residues)
    counts = {}
    for res in residues:
        counts[res] = counts.get(res, 0) + 1
    entropy = 0.0
    for count in counts.values():
        p = count / n
        entropy -= p * math.log2(p)
    return entropy


def per_column_conservation(alignment: list[str]) -> list[float]:
    if not alignment:
        return []
    num_seqs = len(alignment)
    seq_len = len(alignment[0])
    scores = []
    for col_idx in range(seq_len):
        col = [row[col_idx] for row in alignment]
        gap_ratio = sum(1 for c in col if c == "-") / num_seqs
        if gap_ratio <= 0.5:
            cons = MAX_ENTROPY - column_entropy(col)
            scores.append(max(0.0, cons))
        else:
            scores.append(0.0)
    return scores


def conservation_score(alignment: list[str]) -> float:
    if not alignment:
        return 0.0
    num_seqs = len(alignment)
    seq_len = len(alignment[0])
    valid_scores = []
    for col_idx in range(seq_len):
        col = [row[col_idx] for row in alignment]
        gap_ratio = sum(1 for c in col if c == "-") / num_seqs
        if gap_ratio <= 0.5:
            cons = MAX_ENTROPY - column_entropy(col)
            valid_scores.append(max(0.0, cons))
    if not valid_scores:
        return 0.0
    return sum(valid_scores) / len(valid_scores)