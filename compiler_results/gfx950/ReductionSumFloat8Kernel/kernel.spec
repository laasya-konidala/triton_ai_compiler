// Workgroup (0, 0, 0) adds the first tile to an initially zero accumulator.
dim B;
dim D;
dim TILE;
array x[B, D];
array output[B];

output[b] = where(b == 0, sum(k in 0..TILE, x[b, k]), unwritten);
