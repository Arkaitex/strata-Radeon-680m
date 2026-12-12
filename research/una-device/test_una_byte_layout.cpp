#include "una_byte_layout.hpp"
#include <cassert>
#include <iostream>
using namespace strata::una;
int main(){
    std::string a(64,'a'),b(64,'b');ByteLayout g({97,98,-1,97},a,b);
    assert(g.offsets[97]==0&&g.offsets[98]==2&&g.offsets[99]==3&&g.offsets[256]==3&&g.offsets[257]==4);
    assert((g.members==std::vector<int32_t>{0,3,1,2}));
    std::array<float,256>d{};d[97]=2.f;std::vector<float>x{1.f,2.f,3.f,-std::numeric_limits<float>::infinity()};auto old=x;
    assert(!apply_host(x,g,d,a,b,false)&&x==old);assert(apply_host(x,g,d,a,b,true));assert(x[0]==3.f&&x[1]==2.f&&x[2]==3.f&&x[3]==old[3]);
    bool caught=false;try{apply_host(x,g,d,b,a,true);}catch(const std::invalid_argument&){caught=true;}assert(caught);
    d[97]=std::numeric_limits<float>::quiet_NaN();caught=false;old=x;try{apply_host(x,g,d,a,b,true);}catch(const std::invalid_argument&){caught=true;}assert(caught&&x==old);
    caught=false;try{ByteLayout bad({256},a,b);}catch(const std::invalid_argument&){caught=true;}assert(caught);
    d[97]=2.f;x[1]=std::numeric_limits<float>::infinity();old=x;assert(!apply_host(x,g,d,a,b,true)&&x==old);
    std::cout<<"UNA host layout and patch checks passed\n";
}
