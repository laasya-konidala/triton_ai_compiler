dim D;
dim HALF;
array input[D];
array cos[D];
array sin[D];
array output[D];

output[i] = input[i] * cos[i] +
    where(i < HALF, -input[i + HALF], input[i - HALF]) * sin[i];
