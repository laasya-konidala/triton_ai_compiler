dim M;
dim N;
dim K;
dim TM;
dim TN;
array a[M, K];
array b[K, N];
array c[TM, N];

c[i, j] = where(j < TN, sum(k in 0..K, a[i, k] * b[k, j]), unwritten);
