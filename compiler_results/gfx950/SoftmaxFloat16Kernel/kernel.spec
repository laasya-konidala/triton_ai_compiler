dim D;
array input[D];
array output[D];

output[i] = let(peak, max(k in 0..D, input[k]),
    exp(input[i] - peak) / sum(j in 0..D, exp(input[j] - peak)));
