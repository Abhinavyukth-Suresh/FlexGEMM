#include <stdio.h>
#include "flexgemm.h"
int main(void){
    double a[]={1,2,3,4,5,6}, b[]={1,2,3,4,5,6}, c[4];
    if(fg_dgemm(2,3,2,a,b,c,3,2,2,0)) return 1;
    printf("%s: [%g %g; %g %g]\n",fg_backend(),c[0],c[1],c[2],c[3]);
    return !(c[0]==22 && c[1]==28 && c[2]==49 && c[3]==64);
}
