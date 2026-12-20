dim M;
dim N;
dim K;
dim TM;
dim TN;
array a[M, K];
array b[K, N];
array d[M, N];
array c[TM, N];

c[i, j] = where(j < TN,
    let(z, sum(k in 0..K, a[i, k] * b[k, j]) + d[i, j], z / (1 + exp(-z))),
    unwritten);
