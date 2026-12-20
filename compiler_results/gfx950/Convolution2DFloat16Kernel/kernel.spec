// The first tile spans consecutive spatial positions in batch 0.
dim CIN;
dim IH;
dim IW;
dim COUT;
dim OH;
dim OW;
dim KH;
dim KW;
dim TILE;
array x[CIN, IH, IW];
array weight[COUT, CIN, KH, KW];
array output[COUT, OH, OW];

output[co, h, w] = where(h * OW + w < TILE,
    sum(ci in 0..CIN, sum(r in 0..KH, sum(s in 0..KW,
        x[ci, h + r, w + s] * weight[co, ci, r, s]))),
    unwritten);
