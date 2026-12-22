#include "../src/BodyRuns.h"
#include <cstdio>
using namespace RB::Runs;
int main(int argc,char**argv){
  // torso: cylinder r=12, z 0..50, tilted belly (radius grows at bottom), dome on top; seam at u=0 duplicated
  Mesh m; int NU=48, NZ=40; float H=50;
  auto R=[&](float z){ return 12.f + 2.5f*std::sin(z/H*3.14159f); };
  for(int j=0;j<=NZ;j++) for(int i=0;i<=NU;i++){
    float u=i/(float)NU*6.2831853f, z=j*H/NZ, r=R(z);
    m.pos.push_back({r*std::cos(u), r*std::sin(u), z});
    m.nrm.push_back(norm(V3{std::cos(u),std::sin(u),0}));
    m.weld.push_back(j*NU + (i%NU));
  }
  auto id=[&](int i,int j){return j*(NU+1)+i;};
  for(int j=0;j<NZ;j++) for(int i=0;i<NU;i++){
    int a=id(i,j),b=id(i+1,j),c=id(i+1,j+1),d=id(i,j+1);
    // alternate winding orientation on purpose to test normal orientation
    if((i+j)%2){ m.idx.insert(m.idx.end(),{(uint32_t)a,(uint32_t)b,(uint32_t)c,(uint32_t)a,(uint32_t)c,(uint32_t)d}); }
    else { m.idx.insert(m.idx.end(),{(uint32_t)a,(uint32_t)c,(uint32_t)b,(uint32_t)a,(uint32_t)d,(uint32_t)c}); }
  }
  m.BuildAdjacency();
  Rng rng; rng.s = argc>1?atoi(argv[1]):12345;
  std::vector<Wound> ws;
  // wounds at various spots: (u index, z row, heavy)
  int spots[][3]={{0,30,0},{10,34,1},{36,20,0},{24,28,0}};
  for(auto&s:spots){ int t=(s[1]*NU+s[0])*2; ws.push_back(MakeWound(t,{0.3f,0.3f,0.4f},2.4f,s[2],rng)); }
  for(int f=0;f<60*30;f++) for(auto&w:ws) Step(w,m,1/60.f,rng);
  int nr=0,dr=0; for(auto&w:ws) for(auto&r:w.runs){ nr++; if(r.dripped)dr++;
    printf("RUN %d %.2f\n",(int)r.pts.size(), r.lifetime);
    for(size_t i=0;i<r.pts.size();i++){ V3 p=m.Point(r.pts[i].tri,r.pts[i].bary); printf("%f %f %f %f\n",p.x,p.y,p.z,DrawWidth(r,m,i)); } }
  fprintf(stderr,"runs %d dripped %d\n",nr,dr);
}
