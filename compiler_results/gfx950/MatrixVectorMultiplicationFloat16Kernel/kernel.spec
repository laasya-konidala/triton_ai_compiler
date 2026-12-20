dim M;
dim K;
dim TM;
array a[M, K];
array x[K];
array y[TM];

y[i] = sum(k in 0..K, a[i, k] * x[k]);
