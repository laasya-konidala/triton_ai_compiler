dim D;
array x[D];
array weight[D];
array output[D];

output[i] = x[i] * weight[i] /
    sqrt(sum(k in 0..D, x[k] * x[k]) / D + 0.000001);
