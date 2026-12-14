#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include <string>
using namespace std;
struct Edge { double pos,y,gap; };
constexpr double L=M_PI*400., De=400.*214./614.;
struct Case {
 int block,seed,n,density;
 double wheel,rpm,depth,cap[5];
};
void simulate(const Case &c,ostream& os,double advance){
 mt19937_64 gen(c.seed);
 auto uniform=[&](){return generate_canonical<double,53>(gen);};
 double start[20];for(double &s:start)s=L*uniform();
 double o=.1;
 int count=poisson_distribution<int>(4*L*c.density)(gen);
 vector<Edge> edges(count);
 for(auto &e:edges)e={uniform()*L,uniform()*4,uniform()*.01};
 sort(edges.begin(),edges.end(),[](auto x,auto y){return x.pos<y.pos;});
 double f=c.rpm/60,vs=c.wheel*1000,vw=M_PI*214*f,r=vw/(vs+vw),dx=4./c.n;
 for(double h0:{0.,.0002})for(int mode=0;mode<4;mode++){
 if(advance!=.02 && (mode!=2 || h0==0))continue;
 vector<double> profile(5*c.n,.003);
 for(int j=0;j<20;j++){
  if(mode==1)fill(profile.begin(),profile.end(),.003);
  if(j && mode>=2)for(double &z:profile)z+=c.depth*.001*(mode==2?advance:1.);
  double before=accumulate(profile.begin(),profile.end(),0.)*dx;
  double removed=0,recovered=0,cut2=0,all2=0,maxchip=0,ra=0;
  long hits=0;
  for(int site=0;site<5;site++){
   double phi=fmod(o+site/5.,1.);
   double cap=c.cap[site],span=sqrt(De*cap)/r;
   assert(span<L/2);
   for(double rev=phi;rev<10*f;rev++){
    double phase=fmod(start[j]+rev*vs/f,L);
    for(int lap=1;lap>=-1;lap--){
     double center=phase+lap*L;
     auto it=lower_bound(edges.begin(),edges.end(),center-span,[](Edge e,double x){return e.pos<x;});
     for(;it!=edges.end() && it->pos<=center+span;++it){
      double u=(it->pos-center)*r;
      double tip=u*u/De+it->gap;
      if(tip>=cap)continue;
      double width=sqrt(.1*(cap-tip));
      double cut=0,def=0;
      int lo=floor((it->y-width)/dx),hi=ceil((it->y+width)/dx);
      for(int k=lo;k<hi;k++){
       double d=(k+.5)*dx-it->y;
       double bottom=tip+d*d/.1;
       if(bottom>=cap)continue;
       double &z=profile[site*c.n+(k+c.n)%c.n];
       double h=min(z,cap)-bottom;
       if(h<=0)continue;
       double chip=h*h/(h+h0);
       z-=chip;
       cut+=chip*dx;def+=(h-chip)*dx;
       maxchip=max(maxchip,h);
      }
      if(cut>0){++hits;removed+=cut;recovered+=def;cut2+=cut*cut;all2+=(cut+def)*(cut+def);}
     }
    }
   }
   for(int a=0;a<5;a++){
    auto first=profile.begin()+site*c.n+a*c.n/5;
    double m=accumulate(first,first+c.n/5,0.)/(c.n/5);
    for(int k=0;k<c.n/5;k++)ra+=abs(first[k]-m)*1000/(5*c.n);
   }
  }
  double after=accumulate(profile.begin(),profile.end(),0.)*dx;
  double residual=abs(before-after-removed);
  assert(residual<1e-9 && *min_element(profile.begin(),profile.end())>=-1e-12 && all2+1e-15>=cut2);
  os<<c.block<<','<<j+1<<','<<c.seed<<','<<c.n<<','<<c.density<<','<<h0<<','<<mode<<','<<ra<<','<<removed<<','<<recovered<<','<<cut2/50<<','<<all2/50<<','<<hits<<','<<maxchip<<','<<residual<<'\n';
 }
 }
}
int main(int argc,char **argv){
 cout<<setprecision(15)<<"block,position,seed,n,density,h0,mode,ra,removed,recovered,cut2,all2,hits,maxchip,balance\n";
 Case c;
 while(cin>>c.block>>c.seed>>c.n>>c.density>>c.wheel>>c.rpm>>c.depth){
  for(double &v:c.cap){cin>>v;assert(v>0);}
  simulate(c,cout,argc>1?stod(argv[1]):.02);
 }
}
