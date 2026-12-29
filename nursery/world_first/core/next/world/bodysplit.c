/* prints for each birth 2001..2048 whether the birth whose sounds it is given (the next one) has the same ears */
#define BODIES 1
#define main wakes_main
#include "wakes.c"
#undef main
int main(void){ for(uint64_t b=2001;b<=2048;b++){ const uint64_t o=b+1>2048?2001:b+1; body(b); const int x=(int)ear[0]; body(o); const int y=(int)ear[0]; printf("%llu %d\n",(unsigned long long)b,x==y); } return 0; }
