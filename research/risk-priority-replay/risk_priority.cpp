#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
using namespace std;
using Edges=vector<array<int,4>>;
const int INF=100000000, A=4;
struct Map {int w,n;Edges nbr,open;};
Map gen(int w,int seed,bool loops) {
 int n=w*w;Map m{w,n,Edges(n),Edges(n)};mt19937 rng(seed);
 for(int s=0;s<n;s++){m.nbr[s]={s>=w?s-w:-1,s%w<w-1?s+1:-1,s<n-w?s+w:-1,s%w?s-1:-1};m.open[s].fill(0);}
 vector<int> st{0},seen(n);seen[0]=1;
 while(st.size()){
   int s=st.back(),nxt[4],k=0;
   for(int a=0;a<A;a++){int t=m.nbr[s][a];if(t>=0&&!seen[t])nxt[k++]=a;}
   if(!k){st.pop_back();continue;}
   int a=nxt[rng()%k],t=m.nbr[s][a];m.open[s][a]=m.open[t][(a+2)%4]=1;seen[t]=1;st.push_back(t);
 }
 if(loops)for(int s=0;s<n;s++)for(int a=0;a<A;a++){
  int t=m.nbr[s][a];if(t>s&&!m.open[s][a]&&rng()%3==0)m.open[s][a]=m.open[t][(a+2)%4]=1;
 }
 return m;
}
vector<int> dist(const Map&m,const Edges &mem,bool optimism){
 vector<int>d(m.n,INF),queue(m.n);int head=0,tail=0;
 d[m.n-1]=0;queue[tail++]=m.n-1;
 while(head<tail){int s=queue[head++];for(int a=0;a<A;a++){
   int t=m.nbr[s][a];if(t>=0&&d[t]==INF&&(mem[s][a]>0||(optimism&&mem[s][a]==0))){d[t]=d[s]+1;queue[tail++]=t;}
 }}
 return d;
}
#include <set>
#include <cassert>
struct Out{int hit=0,stable=0,bump=0,rerank=0,probe=0;long long backups=0;double sec=0;};
Out train(const Map&m,int seed,int mode,int replay,int B,int opt){
 auto begin=chrono::steady_clock::now();
 constexpr double alpha=.4,gamma=.995;
 int S=m.n, goal=S-1;
 vector<double> Q(4*S),D(4*S),prior(4*S),V(S);
 vector<int> next(4*S,-1),seen,visited(S);
 vector<vector<int>> pred(S);
 set<pair<double,int>> pending;
 mt19937 rng(seed), rr(seed^0x12fa384u);
 Out o;int s=0,streak=0;const int K=replay?4:0;
 auto greedy=[&](int z){int a=0;for(int j=1;j<4;j++)if(Q[4*z+j]>Q[4*z+a]+1e-11)a=j;return a;};
 auto step=[&](int z,int a){return m.open[z][a]?m.nbr[z][a]:z;};
 auto target=[&](int j){int p=next[j];return p==goal?0.0:-1.0-((mode==3&&p==j/4)?2:0)+gamma*V[p];};
 auto refresh=[&](int j){
  if(prior[j]>0)pending.erase({prior[j],j});
  double x=abs(target(j)-Q[j])*(replay==3?1+0.5*D[j]:1);prior[j]=x>1e-11?x:0;
  if(prior[j]>0)pending.insert({prior[j],j});
 };
 auto backup=[&](int j,double w){
  int z=j/4;double old=V[z];Q[j]+=w*(target(j)-Q[j]);V[z]=*max_element(&Q[4*z],&Q[4*z]+4);
  if(replay>=2){refresh(j);if(V[z]!=old)for(int k:pred[z])if(k!=j)refresh(k);}
 };
 auto eval=[&](int stamp){
  int z=0,cap=opt*11/10;
  for(int l=0;l<cap;l++){visited[z]=stamp;int p=step(z,greedy(z));if(p==goal)return true;if(visited[p]==stamp)return false;z=p;}
  return false;
 };
 for(int t=1;t<=B;t++){
   unsigned u=rng(),v=rng(),w=rng();int i=4*s,a=greedy(s);
   if(u%100<20){int base=v%4;a=base;if((mode==1||mode==2)&&w%4<3){
    for(int k=1;k<4;k++){int b=(base+k)%4;if(D[i+b]<D[i+a]-1e-12)a=b;}
    if(a!=base && step(s,base)!=s)o.rerank++;
   }}
   int j=i+a,p=step(s,a),c=p==s;
   if(next[j]<0){next[j]=p;seen.push_back(j);pred[p].push_back(j);}else assert(next[j]==p);
   backup(j,alpha);
   if(mode==1||mode==2){
    double n=(mode==2&&p!=goal)? .225*(D[4*p]+D[4*p+1]+D[4*p+2]+D[4*p+3]):0;
    D[j]+=alpha*(c+n-D[j]); if(replay==3)refresh(j);
   }
   for(int k=0;k<K;k++){int aidx=(replay>=2&&!pending.empty())?pending.rbegin()->second:seen[rr()%seen.size()];backup(aidx,1.0);o.backups++;}
   o.bump+=c;if(p==goal&&!o.hit)o.hit=t;s=p==goal?0:p;
   if(t%250==0){bool ok=eval(t);if(ok&&!o.probe)o.probe=t;streak=ok?streak+1:0;if(streak==3&&!o.stable)o.stable=t;}
 }
 assert(o.backups==1LL*B*K);
 o.sec=chrono::duration<double>(chrono::steady_clock::now()-begin).count();return o;
}
int main(int argc,char**argv){
 int n=argc>1?stoi(argv[1]):24,seed=argc>2?stoi(argv[2]):8251,B=argc>3?stoi(argv[3]):60000;
 cout<<"w,loop,seed,mode,replay,budget,opt,first,qual,stable,bumps,non_bump_reranks,extra_updates,seconds\n";
 for(int w:{20,40})for(int f:{1})for(int i=0;i<n;i++){
  int x=seed+i;auto m=gen(w,x,f);int opt=dist(m,m.open,false)[0];assert(opt<INF);
  for(auto [mode,replay]: {pair{0,0},pair{0,2},pair{3,2},pair{2,2},pair{2,3}}){
   auto o=train(m,x*17+831,mode,replay,B,opt);
   cout<<w<<','<<f<<','<<x<<','<<mode<<','<<replay<<','<<B<<','<<opt<<','<<o.hit<<','<<o.probe<<','<<o.stable<<','<<o.bump<<','<<o.rerank<<','<<o.backups<<','<<o.sec<<'\n';
  }
 }
}
