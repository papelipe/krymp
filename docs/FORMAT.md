# Krymp bitstream, version 0

This describes what a decoder has to do. The reference is `krymp.h`, `screen.h`, `filters.h`, `grain.h` and `decoder.h`.
If this text and the source disagree, the source wins and the text has a bug. The format is experimental and may change.

All arithmetic is integer. `>>` is an arithmetic shift (rounds down). `/` truncates towards zero, as in C.
`clip(v, a, b)` limits v to a..b. `log2` is only used on powers of two unless marked `ilog2` (position of the highest set bit).
"Level" means a quantised coefficient. Planes are numbered 0 = Y, 1 = Cb, 2 = Cr.

Two generated files hold normative data:
- `tables.h`: `stretchT`, `squashT`, `dctT`, `dstT`, `radLumaT`, `radChromaT`, `sizeT`, `stepT`, `cubicT`. Comments there give the formulas. The literals count, not the formulas.
- `priors.h`: start state of the entropy model.

## 1. File layout

| Field | Size | Meaning |
|---|---|---|
| signature | 3 bytes | `F5 4B 79` |
| version and flags | 1 byte | top 3 bits: version, 0 here. Low 5 bits: flags |
| width, height | varint each | 1..65535, product at most 400,000,000 |
| quality | 1 byte | q = 0..127, lower is better. Values above 127 are invalid |
| chunk area | only with flag 4 | varint length, then that many bytes |
| picture data | rest | one arithmetic coded stream |

Varint: 7 bits per byte, lowest first, bit 7 set means more bytes follow, at most 4 bytes.

Flags: 1 = screen content tools, 2 = grain, 4 = chunk area present. 8 and 16 are reserved. A decoder must refuse a file with an unknown version or flag.

Chunk area: a sequence of id (1 byte), varint length, payload. Skip chunks with an unknown id. If bit 7 of an unknown id is set, refuse the file. No ids are assigned yet. Intended uses are colour profile, orientation and similar metadata.

## 2. Picture geometry

The coded size W x H is the picture size rounded up to multiples of 8. Decode W x H and crop at the right and bottom.
Samples have 10 bits (0..1023), all three planes at full resolution. All planes start at 512.

State is kept per 4x4 unit: decoded flag, luma mode, block width and height (log2), energy class per plane (5.4), band magnitudes per plane (5.5), step offset (dq), tool.
All of it starts at 0. A unit is available when it lies inside W x H and its decoded flag is set.

## 3. Arithmetic decoder

A carryless binary range coder with 32-bit bounds. Start: `lo = 0`, `hi = 0xFFFFFFFF`, `x` = first 4 bytes, big endian. Missing bytes at the end read as 0.

Decode one bit with P(1) = p / 65536:

    mid = lo + (((hi - lo) * p) >> 16)          (64-bit product)
    if x <= mid: bit = 1, hi = mid   else: bit = 0, lo = mid + 1
    while top bytes of lo and hi are equal: lo <<= 8; hi = hi << 8 | 255; x = x << 8 | next byte

An encoder drops at most 4 trailing zero bytes. A file is damaged if the decoder reads more than 4 bytes past the end. The reference checks this after each 64x64 area and at the end.

### 3.1 Contexts

A context has two estimates of P(1), `p` (slow) and `f` (fast), 16 bits each, and a counter n. Its probability is `(p + f) >> 1`. After a bit, with t = 65535 for a 1 and 0 for a 0:

    p += ((t - p) * R(n)) >> 15;  f += ((t - f) * R(min(n, 25))) >> 15;  if n < 250: n += 1
    R(i) = 327680 / (10 i + 16)

An untrained context starts with p = f = 32768, n = 0.

### 3.2 Four ways to code a bit

- **half**: p = 32768.
- **bin(c)**: one context. Its probability is limited to 32..65503.
- **bin3(c0, c1, c2, set)**: mix of three contexts with weight vector `w3[set]`.
- **mix(c0..c5, set, set2)**: mix of six contexts with the sum of the weight vectors `w[set]` and `w[set2]`.

For the two mixing forms, with st_i = `stretchT[prob_i >> 4]`:

    s   = sum(weight_i * st_i) in 64 bits, shifted right by 16
    j   = clip((s * 2) / 3 + 2048, 0, 4095);   P = squashT[j]
    err = (bit ? 65535 : 0) - P
    each weight += (st_i * err * rate) >> 19

`mix` updates both vectors with the same increments. The rate is 10 for bin3 and 3 for mix (6 for palette indices). Contexts are updated after the weights.

### 3.3 Start state

`prior_c[i]` is one byte v per context: 0 means untrained. Otherwise with v' = v - 1:
p = f = `squashT[2048 + (v' % 63 - 31) * 42]` and n = {3, 8, 17, 30}[v' / 63].
`prior_w` holds the weights divided by 4: 162 vectors of 6 for `w`, then 132 vectors of 3 for `w3`.

With the screen flag set, contexts below `C_PART` start untrained. The contexts from `C_PART` up to the end of the plain screen contexts use `sprior_c`. The hashed palette contexts start untrained. The weights come from `sprior_w` (186 vectors of 6, then 132 of 3).

Context numbers: section 5 gives, for each syntax element, the contexts as (table, index). The tables lie one after the other in the order of the enum in `krymp.h` (`C_A`, `C_B`, ...). That enum gives their sizes. The order matters only for reading `prior_c`.

## 4. Partitioning

The picture is a raster of 64x64 areas. Each is a quadtree node. A node outside W x H (its top left corner) is skipped without any bits.

`node(x, y, S, dq)`:
1. If the node is not completely inside W x H it is split. No bits. Otherwise, if S > 4, read the partition: NONE, SPLIT, H (two halves on top of each other) or V (side by side). Nodes of size 4 are NONE.
2. If S = 32, or S = 64 and the partition is not SPLIT, read a step offset (4.2). It applies to everything in this node.
3. SPLIT: four nodes of size S/2 in raster order. NONE: one leaf of S x S.
4. H or V: for each half i = 0, 1 read a sub type: WHOLE (one leaf, S x S/2 or S/2 x S), STRIPS (two leaves of ratio 4:1, S x S/4 or S/4 x S) or SQUARES (two nodes of size S/2 that may split further). Then decode that half before reading the next sub type.

Leaves therefore have sides 4..64 and a ratio of 1:1, 2:1 or 4:1.

### 4.1 Partition and sub type syntax

Partition: `b0` = is SPLIT. If not, `b1` = is H or V. If so, `b2` = is V. All use bin3 with contexts (P0, P1, P2) + bit number, weight set PART + bit number. With l = log2 S and lwA, lwA2 = log2 width of the unit above the first and the last column, lhL, lhL2 = log2 height of the unit left of the first and the last row (6 if outside the picture):
- a = lwA < l, b = lhL < l. o = the unit above exists and lwA < l - 1, and there is no unit to the left or lhL < l - 1.
- P0 = (l-2) * 5 + (o ? 4 : 2a + b). P1 = (l-2) * 36 + 4e + 2 (lwA2 < l) + (lhL2 < l), with e the sum of the energy classes (5.4) for luma. P2 = (l-2) * 25 + (lwA-2) * 5 + (lhL-2). Each times 3.

Sub type of half i, base context C_SUB + ((l-3) * 2 + i) * 6 + (i ? 2 * type of half 0 : 0), with WHOLE = 0, STRIPS = 1, SQUARES = 2:
- S = 8 has no strips. If half 0 is SQUARES, half 1 may not be SQUARES (that is the ordinary split). If neither is allowed, the type is WHOLE and nothing is read.
- bin(base) = 0: WHOLE. If only one other type is allowed, that is it. Otherwise bin(base + 1) = 1: SQUARES, 0: STRIPS.

### 4.2 Step offset

Coded as a difference from the previous one in decoding order (0 at the start), contexts C_DQ: bin(0) = 0 means no change. Then bin(1) is the sign (1 = negative) and the magnitude counts up from 1 while bin(2 + min(i, 20)) = 1 and i < 40. The result is limited to -100..100.

## 5. Leaves

Order inside a leaf: tool (screen files only), luma mode, luma coded flag, transform types, luma levels, chroma mode, CfL factors, then for Cb and Cr: coded flag, levels. Then prediction and reconstruction of the three planes.

Notation: lw, lh = log2 of width and height. `sz25` = (lw-2) * 5 + lh - 2. `area` = min(8, lw + lh - 4). `szc` = 0, 1, 2 for lw + lh <= 5, <= 8, larger.

`class(mode)`: 0 for modes 0 and 1, 1 for 9..27, 2 for 41..59, otherwise 3.

### 5.1 Luma mode

67 modes: 0 planar, 1 DC, 2..66 angular (18 horizontal, 50 vertical). A list of six candidates is built from L = mode of the unit left of the bottom row and A = mode of the unit above the last column (0 if not available). Add in this order, skipping duplicates, until there are six: L, A, 0, 1, then if L > 1: L+1, L-1, if A > 1: A+1, A-1, then 50, 18, 54, 46. The +1 and -1 wrap around within 2..66.

bin3 number 0: is the mode in the list? If yes, a unary index follows (up to 5 bits, a 1 means go on), bin3 number 1 + i. Contexts, each + bin number: C_MPM + szc * 8; C_MPM1 + (nk * 25 + sz25) * 8; C_MPM2 + candidate0 * 8; weight set W_MPM. nk = 0 if the first two candidates are both < 2, 1 if only the first is, 2 if only the second is, 3 if they differ by less than 4, else 4.
If no: a 6-bit number v, highest bit first, coded as a binary tree with bin(C_MODE + r), r = 1 at the start and r = 2r + bit. Then for each candidate in rising order: if v >= candidate, v += 1. Limit to 66.

### 5.2 Chroma mode

bin3 with contexts C_CM + szc * 5, C_CM1 + luma mode * 5, C_CM2 + (k * 25 + min(4, e1) * 5 + min(4, e2)) * 5, each + bin number, weight set W_CM + bin number. k = 0 without luma levels, 1 if the luma end position is < 8, else 2. e1, e2 = neighbour energy (5.4) of Cb and Cr.
Bin 0: chroma from luma (CfL). Bin 1: same mode as luma. Bin 2 = 1: vertical or horizontal, bin 3 = 1: horizontal. Bin 2 = 0: planar or DC, bin 4 = 1: DC.
Numbers for contexts: same = 0, CfL = 1, planar = 2, DC = 3, vertical = 4, horizontal = 5.

CfL factors for Cb, then Cr, base C_CFL + 24 * p: bin(0) = 0 gives factor 0. Sign: bin(1 + k), k = 0 for Cb or if the Cb factor is 0, 1 if it is positive, 2 if negative; 1 = negative. Magnitude: from 1 upwards while bin(4 + min(i, 19)) = 1 and i < 32.

### 5.3 Coded flag and transform type

Coded flag, bin3, weight set W_CBF + plane:
- C_CBF + ((plane * 9 + area) * 3 + number of neighbours (left, above, at the middle of the side) with energy > 0) * 3 + o. o = 0 for luma. For Cb, o = luma coded. For Cr, o = 2 if Cb is coded, else luma coded.
- C_CBF1 + (plane * 9 + area) * 9 + neighbour energy
- C_CBF2 + ((plane * 12 + k) * 3 + o) * 25 + sz25. k = 6 + chroma mode number for chroma. For luma: 0 planar, 1 DC, else 1 + class.

Transform type: only for luma, only if both sides are <= 32 and luma is coded. Otherwise DCT both ways. Two bins, horizontal then vertical, 1 = DST-VII, 0 = DCT-II. bin3 contexts, each + (0 for the first bin, 1 + first bin for the second): C_TX + (sz25 * 4 + class) * 3; C_TX1 + (mode * 3 + szc) * 3; C_TX2 + (area * 9 + neighbour energy) * 3; weight set W_TX with the same offset. tx = horizontal + 2 * vertical.

### 5.4 Energy class

After a leaf, for each plane: 0 if no levels. Otherwise r = (sum of |level|) * 32 / (w * h), class 1 for r < 1, 2 for r < 4, 3 for r < 16, else 4. "Neighbour energy" is the class of the unit left of the middle row (y + h/2) plus that of the unit above the middle column, 0 outside the picture.

### 5.5 Frequency bands

Levels exist for the lowest min(32, w) x min(32, h) frequencies. Position (x, y) has fx = 16x >> lw, fy = 16y >> lh, r = fx + fy. Band 0: r < 2. Band 10: r >= 15. Otherwise the base is 1 (r < 5), 4 (r < 9) or 7, plus 0 if fx > 2 fy, 1 if fy > 2 fx, else 2.

After a leaf each plane stores per band min(255, (16 * sum |level| + n/2) / n), n = number of positions in the band. If band 3 has no positions it gets (band1 + band2 + 1) >> 1. Leaves without levels store 0. Palette leaves store 0 as well.

For a new block the neighbour value of a band is the rounded mean over 4 sample points on the left side (rows y + (h (2k+1) >> 3), k = 0..3) and 4 above, whichever exist: (sum + 4) >> 3 for both sides, (sum + 2) >> 2 for one, 0 for none. Then `bq[band]` = number of thresholds {1, 2, 3, 5, 8, 12, 18, 28, 44, 76, 140} that are <= that value.

### 5.6 Coefficient levels

Scan: positions sorted by k * 128 + t, then by y * min(32, w) + x, with k = x * (64 / w) + y * (64 / h) and t = x if k / max(64/w, 64/h) is odd, else y.

**End position** eob (1..number of positions), coded as length k = ilog2(eob) and the bits below. mx = log2 of the number of positions. Unary k with bin3 number i = 0.. while i < mx, 1 = go on. Contexts, each + i:
- C_EOB + (plane * 25 + sz25) * 24 + (luma and neighbour energy > 2 ? 12 : 0)
- C_EOB1 + ((plane * 9 + area) * 30 + 6 top + min(5, (bq1 + bq2 + bq3) / 3 + (bq4 > 0))) * 12. top = 0 if bq1..bq10 are all 0. Otherwise for the highest band b with bq > 0: 4 if b = 10, else (b + 2) / 3.
- C_EOB2 + (sz25 * 16 + tx * 4 + mc) * 36 + plane * 12. For chroma tx = 0. mc = class of the luma mode for luma and for chroma mode "same", else 0.
- weight set W_EOB + (chroma ? 12 : 0) + i

If k = mx, eob = 2^mx. Otherwise k more bits, highest first, after a leading 1: the first with bin(C_EOBX + ((chroma) * 12 + k) * 3), the second with that + 1 + first bit, the rest with half.

**Levels** are read from the last position to the first. For each: significant? (skipped for the last position, it is always significant), above 1?, above 2?, remainder, sign. The three questions use `mix`, with the context tables below, set and set2, each shifted by one block (stride) per question. |level| is stored in a map a(x, y) that is 0 outside the block and for positions not read yet.

With r = a(x+1, y), b = a(x, y+1), d = a(x+1, y+1), r2 = a(x+2, y), b2 = a(x, y+2), s = r + b + d + r2 + b2, g = s + r + b + a(x+2, y+1) + a(x+1, y+2); mq = `mqT[min(31, s)]`, z = `zoneT[x + y]`, B = band, q = bq[B], c = chroma ? 1 : 0, u = 0, 1, 2 for the question:

| Context | Index | Stride |
|---|---|---|
| C_A | plane * 162 + 9z + mq | 54 |
| C_B | c * 4800 + sz25 * 64 + 8 bT[y] + bT[x] | 1600 |
| C_C | plane * 1296 + (12 mq + e) * 4 + min(z, 3) | 432 |
| C_D | c * 3840 + (4 tx + mc) * 80 + (4 min(3, bT[y] >> 1) + min(3, bT[x] >> 1)) * 5 + min(mq, 4) | 1280 |
| C_E | c * 2160 + (((4 min(r,3) + min(b,3)) * 3 + min(d,2)) * 3 + min(r2 + b2, 2)) * 5 + max(lw, lh) - 2 | 720 |
| C_H | plane * 1728 + (16 q + fT[min(47, g)]) * 3 + (B = 0 ? 0 : B < 7 ? 1 : 2) | 576 |

e = q for luma. For chroma e = 3 min(2, Y) + m, Y = |luma level| at the same position, m = min(2, |Cb level|) at the same position for Cr, m = min(2, (luma right + luma below + 1) >> 1) for Cb.
set = (3 plane + u) * 9 + area. set2 = 81 + (3 plane + u) * 9 + mq. The small tables `mqT`, `zoneT`, `bT`, `fT` are in `krymp.h`.
If luma (or Cb) has no levels its map is all 0.

**Remainder** v = |level| - 3 as an exponential Golomb code. k = number of 1s in a unary prefix (at most 20), then k bits below a leading 1, minus 1. All with bin3 and offset o into 40-entry groups: prefix bin i: o = min(i, 15). First bit: 16 + min(k, 7). Second bit: 24 + 2 min(k, 7) + first bit. Other bits: half. Groups: C_REM + (16 c + rqT[min(700, g)]) * 40; C_R1 + ((12 c + q) * 4 + (s < 6 ? 0 : s < 12 ? 1 : s < 24 ? 2 : 3)) * 40; C_R2 + (plane * 16 + min(15, (lw + lh - 4) / 2 * 3 + (z < 2 ? 0 : z < 4 ? 1 : 2))) * 40; weight set W_REM + 40 c + o. |level| is limited to 32767. The map a stores at most 30000.

**Sign**, 1 = negative. Luma signs with x + y >= 4 use half. Otherwise bin3. Two running sums per block help: col[x] and row[y], 0 at the start.
Q = min(|level|, 2000) * ((qm(x, y) + 2) >> 2) with qm from section 7. E(l, k) = max(1, (dct[k][0] * edgeN[l] + 32768) >> 16) with the DCT table of size 2^l (always DCT). ex = E(lw, x), ey = E(lh, y).
Class of a sum s against m: with a = |s|: 0 if 8a < m, 1 if 2a < m, 2 if 2a < 3m, else 3. Result 3 + class, or 3 - class if s < 0.
cc = class(col[x], Q ey), cr = class(row[y], Q ex), k = tx for luma, 3 + plane for chroma, zx = min(x, 2), zy = min(y, 2), sg(v) = 0, 1, 2 for zero, positive, negative.
- C_S + ((7k + cc) * 7 + cr) * 9 + 3 zy + zx
- C_S + 2646 + 243 k + n. Luma: n = base 3 digits sg of the signed levels at (x+1, y), (x, y+1), (x+1, y+1), (x+2, y), (x, y+2), first is the highest digit. Chroma: n = ((5 sg(luma level) + t) * 3 + sg(x+1, y)) * 3 + sg(x, y+1), t = 0 for Cb, and for Cr sg(Cb level) * (|Cb level| > 1 ? 2 : 1).
- C_S + 4104 + ((3 md + zy) * 3 + zx) * 3 + min(|level|, 3) - 1, md = luma mode, or 67 + chroma mode number.
- weight set W_SIGN + k

Then col[x] += v ey and row[y] += v ex, with v = Q or -Q. This is only done for signs coded with bin3.

## 6. Intra prediction

References: a row above of w + h samples, a column left of w + h samples and the corner. Units not available are filled: go from the bottom left up to the corner and then to the right, each missing sample copies the previous one. Missing samples at the start copy the first available one. If nothing is available all are 512. a[i], l[i] are the references, a[-1] = l[-1] = corner.

**DC**: mean of the row above if w > h, of the left column if h > w, of both if equal. Rounded.

**Planar**: references smoothed with (1 2 1) / 4 if w * h > 32 (the last index repeats). Then ((w-1-x) l[y] + (x+1) a[w]) * h + ((h-1-y) a[x] + (y+1) l[h]) * w, plus w * h, shifted right by lw + lh + 1.

Planar and DC are then blended with the unfiltered edges. sc = (lw + lh - 2) >> 2, wl = 32 >> min(31, 2x >> sc), wt = 32 >> min(31, 2y >> sc): p = (l[y] wl + a[x] wt + (64 - wl - wt) p + 32) >> 6.

**Angular**: modes >= 34 use the row above as main side, others the left column (compute, then transpose). ang = `angT[66 - mode]` or `angT[mode - 2]`. Main array r: r[0] = corner, r[i+1] = main[i], 7 more samples repeat the last. For ang < 0, r[-k] = side[min(n - 1, -1 + ((k * ia + 256) >> 9))], ia = 16384 / -ang, n = w + h. For ang >= 0, r[-1] = side[0], r[-2] = side[1].
Row j (from 0): pos = (j + 1) * ang, i = pos >> 5, f = pos & 31. The sample at x is a 4 tap filter over r[i + x .. i + x + 3], sum + 64 >> 7, limited to 0..1023.
Taps: (32 - f, 64 - f, 32 + f, f) if the smaller distance of the mode to 18 or 50 is greater than {24, 24, 24, 14, 2, 0, 0}[(lw + lh) >> 1], else `cubicT[f]`. With the second filter and f = 0 the sample is simply r[i + x + 1].
Pure horizontal and vertical (ang = 0): vertical adds ((l[y] - corner) wl + 32) >> 6, horizontal adds ((a[x] - corner) wt + 32) >> 6, limited to 0..1023.

**CfL**: DC prediction of the chroma plane plus (factor * (Y - meanY) + 8) >> 4, limited to 0..1023. Y is the reconstructed luma of this leaf, meanY its rounded mean.

## 7. Dequantisation and inverse transform

Step in 1/4096 sample units: e = clip(4q + 3 dq2, -480, 1152) + 480 with dq2 = 2 dq, step = `stepT[e % 48]` * 2^(e / 48 - 17), rounded to nearest. So the step doubles every 12 quality units. Chroma: (step * 333 + 128) >> 8 for Cb, 282 for Cr.

Weight of position (x, y), in 1/64: X = x * 64 / w, Y = y * 64 / h, rad = table[m (m+1) / 2 + n] with m = max, n = min of X, Y (`radLumaT` or `radChromaT`), slope = max(6, q + 5) for luma, 60 for chroma:

    qm = (sizeT[lw + lh - 4] * (327680 + slope * rad) + 10485760) / 20971520

Coefficient: sh = 18 - cs, cs = 5 - ((lw + lh + 1) >> 1): c = clip((level * qm * step + 2^(sh-1)) >> sh, -32768, 32767), computed in 64 bits.

Inverse transform with the 12-bit basis tables (T[k][n]), rows first, then columns. t = 5 - ((lh + 1) >> 1), s1 = 12 + cs - t, s2 = 12 + t. Each pass: sum(c_k * T[k][n]) + 2^(s-1) >> s, limited to 16 bits. The sums fit 32 bits for any input. The result is added to the prediction and limited to 0..1023.

## 8. Screen content tools (flag 1)

**Tool** (first element of each leaf), contexts S_TOOL: big = (w * h > 256) * 3, L and A = tool of the unit left of and above the first sample (0 intra, 1 copy, 2 palette). bin((L > 0) + (A > 0) + big) = 0: intra. Then bin(6 + (L = 2) + (A = 2) + big) = 1: palette, 0: copy. All leaves of one file with the flag have this element.

State across leaves: a list of up to 48 recent colours and one of 8 recent copy offsets, both in decoding order, starting empty / zero.

**EG(base, v)**: exponential Golomb with 40 contexts. Unary prefix k, at most 14, bin(min index i). First bit below the leading 1: bin(15 + min(k, 11)). Others half. **SG**: EG of |v|, then if not 0 the sign with bin(39).

**Copy**: unary index i < 8 with bin(S_BVI + i), 1 = go on. i < 8 selects a recent offset. i = 8: by = EG(S_BV), bx = SG(S_BV + (by ? 40 : 80)). The prediction for all planes is the area moved by (-bx, -by), taken before deblocking. It must be inside the padded picture and completely decoded. If not the file is damaged, and the reference predicts 512. Luma mode and chroma mode count as DC. Then coded flags, transform type and levels as usual. The offset moves to the front of the list.

**Palette**: the leaf has 1..24 colours and an index per sample, no residual. It counts as mode DC.
1. For each recent colour (stop at 24 taken): bin(S_REUSE + min(i, 23) / 2 + (run > 2 ? 12 : 0)), 1 = take it. run = skipped since the last taken.
2. Number of new colours: EG(S_NEW), limited so that the total is at most 24 and at least 1.
3. New colours have 8-bit precision. Luma: the first is 8 half bits (the darkest), the second is first + EG(S_COL) (the brightest), the others previous + EG(S_COL + 40) starting from the first, limited to the brightest. Y = (v * 1023 + 127) / 255. Chroma p = 1, 2: guess + SG(S_COL + 80 + 40 (p-1) + 80 (more than one colour known)), limited to 0..255, C = clip(512 + (v - 128) * 4, 0, 1023). The guess lies on the line between the darkest and the brightest known colour, see `guessC`.
4. Sort by Y, Cb, Cr.
5. Indices in raster order. Each is a series of yes/no questions: first the indices of the left, above, above right, above left, second left and second above samples without repeats (above goes first if above left = left and above differs), then the remaining indices from dark to bright. The last possible one needs no question. Each question is a `mix` with six hashed contexts, 2^14 per input. `codePix` gives the exact hashes and weight sets. Samples outside the leaf use the index of the nearest palette colour (sum of absolute differences) of the decoded sample, see `pixInit`.
6. The leaf's colours move to the front of the recent list, duplicates removed.

## 9. After the last leaf

**Deblocking.** Strength index: 3 bins, all with context C_DB, highest first. 0 = off. Factor F = {0, 1, 2, 3, 4, 6, 8, 12}. All vertical edges of the picture first, then all horizontal ones, each in raster order of 4x4 units. An edge exists where the unit's coordinate is a multiple of its own leaf size, not at the picture border. Edges of palette leaves are skipped. Step from section 7 with dq2 = sum of the two dq, times F, then the chroma factor. tc = (ps * 102 + 2^22) >> 23, beta = (ps * 358 + 2^22) >> 23. No filter if tc < 1. Decisions and filters for each segment of 4 samples are in `deblock` in `filters.h`.

**Grain** (flag 2). One strength (0..7) and one of 6 shapes per 32x32 area, coded in raster order after the deblocking strength (`codeGrain`). It is added to luma after deblocking (`applyGrain`). It is defined bit exactly, so all decoders show the same picture.

## 10. Conversion to RGB

8-bit RGB = (Y + 1.402 (Cr - 512), Y - 0.344136 (Cb - 512) - 0.714136 (Cr - 512), Y + 1.772 (Cb - 512)) * 255 / 1023, factors in 1/65536 as 91881, -22554, -46802, 116130, rounded to nearest and limited to 0..255. `toRGB` does this in 32 bits. The colour space is that of the source picture (assumed sRGB). Version 0 has no colour profile and no alpha.
