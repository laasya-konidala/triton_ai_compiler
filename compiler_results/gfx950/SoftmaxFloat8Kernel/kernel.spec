dim R;
dim D;
array input[R, D];
array output[R, D];

output[r, i] = let(peak, max(k in 0..D, input[r, k]),
    exp(input[r, i] - peak) / sum(j in 0..D, exp(input[r, j] - peak)));
