// Ravi: forward-only C++ owner forest. Same reference kernels and baseline.
// BND1 fixtures contain17 matrices: no joint-reset encoding in this benchmark.
#define main unused_reference_main
#include "reference.cpp"
#undef main

struct OuterForest {
 struct Item {
  Vec<D> rowSum{},colSum{};
  Mat<D> rowTag{},colTag{};
  bool dirty=false;
  Ptr row,col;
 };
 Persistent&st;size_t N;int depth;std::vector<Item>nodes;
 OuterForest(Persistent&s,uint32_t V):st(s),depth(s.depth){N=size_t(1)<<depth;nodes.resize(2*N);}
 void apply(size_t i,const Mat<D>&row,const Mat<D>&col){
  auto&n=nodes[i];
  if(empty<D>(n.rowSum)&&empty<D>(n.colSum))return;
  n.rowSum=mv<D>(row,n.rowSum);n.colSum=mv<D>(col,n.colSum);
  n.rowTag=n.dirty?mm<D>(row,n.rowTag):row;n.colTag=n.dirty?mm<D>(col,n.colTag):col;n.dirty=true;
 }
 void all(const Mat<D>&row,const Mat<D>&col){apply(1,row,col);}
 void push(size_t i){
  auto&n=nodes[i];if(!n.dirty)return;
  if(i>=N){if(n.row){n.row=st.apply(std::move(n.row),n.rowTag);n.col=st.apply(std::move(n.col),n.colTag);}}
  else{apply(2*i,n.rowTag,n.colTag);apply(2*i+1,n.rowTag,n.colTag);}n.dirty=false;
 }
 std::pair<size_t,std::vector<size_t>>path(uint32_t x){
  size_t i=1;std::vector<size_t>parents;parents.reserve(depth);
  for(int d=depth;d>0;d--){push(i);parents.push_back(i);auto bit=uint32_t(1)<<(d-1);if(x<bit)i*=2;else{x-=bit;i=2*i+1;}}
  push(i);return {i,std::move(parents)};
 }
 void pull(const std::vector<size_t>&parents){for(auto it=parents.rbegin();it!=parents.rend();it++){
  auto i=*it;nodes[i].rowSum=add<D>(nodes[2*i].rowSum,nodes[2*i+1].rowSum);nodes[i].colSum=add<D>(nodes[2*i].colSum,nodes[2*i+1].colSum);
 }}
 std::pair<Ptr,Ptr>take(uint32_t x){
  auto [i,parents]=path(x);auto&n=nodes[i];auto roots=std::make_pair(std::move(n.row),std::move(n.col));n.rowSum={};n.colSum={};pull(parents);return roots;
 }
 void put(uint32_t x,Ptr row,Ptr col){
  auto [i,parents]=path(x);auto&n=nodes[i];n.row=std::move(row);n.col=std::move(col);n.rowSum=n.row->s;n.colSum=n.col->s;pull(parents);
 }
 Vec<M>pairs()const{return add<M>(top(nodes[1].rowSum),top(nodes[1].colSum));}
};

struct StreamingOwner {
 Persistent st;Ptr A,B,C;Vec<M>Z{};OuterForest owners;
 std::vector<int>prev,next;std::vector<uint32_t>last;int head=-1;bool explicitInit;
 uint64_t rho=0,moves=0;
 StreamingOwner(uint32_t V,bool expl):st(V),A(st.zeros.back()),B(A),C(A),owners(st,V),prev(V,-1),next(V,-1),last(V,0),explicitInit(expl){Z[0]=1;}
 void touch(uint32_t x,uint32_t t){
  if(last[x]){if(prev[x]<0)head=next[x];else next[prev[x]]=next[x];if(next[x]>=0)prev[next[x]]=prev[x];}
  prev[x]=-1;next[x]=head;if(head>=0)prev[head]=int(x);head=int(x);last[x]=t;
 }
 Totals step(uint32_t x,uint32_t t,const Event&e){
  auto ax=top(st.get(A,x)),bx=top(st.get(B,x)),dx=top(st.get(C,x));Ptr row,col;
  if(!last[x]){
   if(!explicitInit){row=st.apply(B,lift());col=st.apply(A,lift());}
   else{row=st.zeros.back();col=st.zeros.back();for(uint32_t y=0;y<last.size();y++)if(last[y]){
    row=st.set(std::move(row),y,cat(Vec<M>{},top(st.get(B,y))));col=st.set(std::move(col),y,cat(Vec<M>{},top(st.get(A,y))));
   }}
  }else{auto roots=owners.take(x);row=std::move(roots.first);col=std::move(roots.second);}
  if(last[x])for(int yi=head;yi!=int(x);yi=next[yi]){
   if(yi<0)throw std::runtime_error("Broken recency chain");auto y=uint32_t(yi);rho++;
   auto roots=owners.take(y);auto yr=std::move(roots.first),yc=std::move(roots.second);
   auto yx=top(st.get(yr,x)),xy=top(st.get(yc,x));yr=st.set(std::move(yr),x,Vec<D>{});yc=st.set(std::move(yc),x,Vec<D>{});owners.put(y,std::move(yr),std::move(yc));
   row=st.set(std::move(row),y,cat(xy,top(st.get(B,y))));col=st.set(std::move(col),y,cat(yx,top(st.get(A,y))));moves+=2;
  }
  owners.all(block(e[G0],Mat<M>{},e[B0]),block(e[G0],Mat<M>{},e[A0]));
  row=st.apply(std::move(row),block(e[G1],e[BD0],e[B0]));col=st.apply(std::move(col),block(e[G2],e[AD0],e[A0]));owners.put(x,std::move(row),std::move(col));
  auto aa=add<M>(mv<M>(e[A1],ax),mv<M>(e[ZA],Z));auto bb=add<M>(mv<M>(e[B1],bx),mv<M>(e[ZB],Z));
  auto dd=add<M>(add<M>(mv<M>(e[D1],dx),mv<M>(e[AD1],ax)),add<M>(mv<M>(e[BD1],bx),mv<M>(e[ZD],Z)));
  A=st.set(st.apply(st.set(std::move(A),x,Vec<D>{}),embed(e[A0])),x,pack(aa));
  B=st.set(st.apply(st.set(std::move(B),x,Vec<D>{}),embed(e[B0])),x,pack(bb));
  C=st.set(st.apply(st.set(std::move(C),x,Vec<D>{}),embed(e[D0])),x,pack(dd));Z=mv<M>(e[Z0],Z);touch(x,t);
  return {Z,top(A->s),top(B->s),top(C->s),owners.pairs()};
 }
};

#ifndef EXACT_BINDINGS_NO_MAIN
int main(int argc,char**argv){
 try{
  if(argc!=3&&argc!=4)throw std::runtime_error("Usage: stream METHOD FIXTURE [--trace]");
  bool trace=argc==4&&std::string(argv[3])=="--trace";
  auto in=readInput(argv[2]);std::string method=argv[1];Totals total{};std::array<long double,5*M>fp{};uint64_t rho=0,moves=0;
  auto start=std::chrono::steady_clock::now();
  auto accumulate=[&](uint32_t i){for(int p=0;p<5;p++)for(int j=0;j<M;j++)fp[p*M+j]+=total[p][j]*((i%97)+1);
   if(trace){std::cout<<std::setprecision(17)<<"{\"prefix\":"<<i+1<<",\"totals\":[";bool first=true;for(auto v:total)for(double x:v){if(!first)std::cout<<',';first=false;std::cout<<x;}std::cout<<"]}\n";}
  };
  if(method=="stream_owner"||method=="stream_explicit"){
   StreamingOwner model(in.V,method=="stream_explicit");for(uint32_t i=0;i<in.T;i++){total=model.step(in.ids[i],i+1,in.events[i]);accumulate(i);}rho=model.rho;moves=model.moves;
  }else if(method=="time_owner"){
   Owner model(in.V,in.T,false);for(uint32_t i=0;i<in.T;i++){total=model.step(in.ids[i],i+1,in.events[i]);accumulate(i);}rho=model.rho;moves=model.moves;
  }else if(method=="flat_lazy"){
   Flat model(in.V);for(uint32_t i=0;i<in.T;i++){total=model.step(in.ids[i],i+1,in.events[i]);accumulate(i);}
  }else throw std::runtime_error("Unknown method");
  double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();uint64_t hwm=0;std::ifstream status("/proc/self/status");std::string line;
  while(std::getline(status,line))if(line.rfind("VmHWM:",0)==0){std::istringstream f(line.substr(6));f>>hwm;}
  std::cout<<std::setprecision(17)<<"{\"method\":\""<<method<<"\",\"states\":"<<M<<",\"tokens\":"<<in.T<<",\"names\":"<<in.V<<",\"seconds\":"<<seconds<<",\"post_exec_peak_RSS_KiB\":"<<hwm<<",\"peak_live_inner_nodes\":"<<Node::peak<<",\"sum_rho\":"<<rho<<",\"pair_moves\":"<<moves<<",\"transform_history_arrays\":"<<(method=="time_owner"?3:0)<<",\"totals\":[";
  bool first=true;for(auto v:total)for(double x:v){if(!first)std::cout<<',';first=false;std::cout<<x;}
  std::cout<<"],\"prefix_fingerprint\":[";first=true;for(auto x:fp){if(!first)std::cout<<',';first=false;std::cout<<double(x);}std::cout<<"]}\n";return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
#endif
