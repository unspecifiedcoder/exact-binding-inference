// Ravi: local CPU reference benchmark. No GPU or training-speed claim.
#include <array>
#include <vector>
#include <memory>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <stdexcept>
#include <string>
#include <cstdint>
#include <algorithm>
#include <sstream>
#include <sys/resource.h>
#ifndef STATE_DIM
#define STATE_DIM 2
#endif
constexpr int M=STATE_DIM,D=2*M;
template<int N> using Vec=std::array<double,N>;
template<int N> using Mat=std::array<double,N*N>;
template<int N> Mat<N> eye(){Mat<N>a{};for(int i=0;i<N;i++)a[i*N+i]=1;return a;}
template<int N> Vec<N> add(const Vec<N>&a,const Vec<N>&b){Vec<N>v;for(int i=0;i<N;i++)v[i]=a[i]+b[i];return v;}
template<int N> bool empty(const Vec<N>&a){for(double x:a)if(x!=0)return false;return true;}
template<int N> Vec<N> mv(const Mat<N>&a,const Vec<N>&b){Vec<N>v{};for(int i=0;i<N;i++)for(int j=0;j<N;j++)v[i]+=a[i*N+j]*b[j];return v;}
template<int N> Mat<N> mm(const Mat<N>&a,const Mat<N>&b){Mat<N>v{};for(int i=0;i<N;i++)for(int k=0;k<N;k++)for(int j=0;j<N;j++)v[i*N+j]+=a[i*N+k]*b[k*N+j];return v;}
Vec<M> top(const Vec<D>&v){Vec<M>r;std::copy_n(v.begin(),M,r.begin());return r;}
Vec<D> pack(const Vec<M>&v){Vec<D>r{};std::copy(v.begin(),v.end(),r.begin());return r;}
Vec<D> cat(const Vec<M>&a,const Vec<M>&b){Vec<D>r;std::copy(a.begin(),a.end(),r.begin());std::copy(b.begin(),b.end(),r.begin()+M);return r;}
Mat<D> embed(const Mat<M>&a){Mat<D>r{};for(int i=0;i<M;i++)for(int j=0;j<M;j++)r[i*D+j]=a[i*M+j];return r;}
Mat<D> block(const Mat<M>&a,const Mat<M>&b,const Mat<M>&c){Mat<D>r{};for(int i=0;i<M;i++)for(int j=0;j<M;j++){r[i*D+j]=a[i*M+j];r[i*D+j+M]=b[i*M+j];r[(i+M)*D+j+M]=c[i*M+j];}return r;}
Mat<D> lift(){Mat<D>r{};for(int i=0;i<M;i++)r[(i+M)*D+i]=1;return r;}
enum Key{Z0,ZA,ZB,ZD,A0,AD0,A1,AD1,B0,BD0,B1,BD1,D0,D1,G0,G1,G2};
using Event=std::array<Mat<M>,17>;
struct Input{uint32_t V,T;std::vector<uint32_t>ids;std::vector<Event>events;};
Input readInput(const char*path){
 std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("Cannot open fixture");
 char magic[4];uint32_t dim;Input a;f.read(magic,4);f.read((char*)&dim,4);f.read((char*)&a.V,4);f.read((char*)&a.T,4);
 if(std::string(magic,4)!="BND1"||dim!=M)throw std::runtime_error("Fixture magic/dimension mismatch");
 if(a.V==0||a.T==0)throw std::runtime_error("Empty fixture");
 a.ids.resize(a.T);a.events.resize(a.T);f.read((char*)a.ids.data(),a.T*4);f.read((char*)a.events.data(),a.T*sizeof(Event));
 if(!f)throw std::runtime_error("Truncated fixture");for(auto x:a.ids)if(x>=a.V)throw std::runtime_error("ID outside fixture bounds");return a;
}

struct Node;using Ptr=std::shared_ptr<Node>;
struct Node{
 Vec<D>s;Mat<D>tag;bool dirty;Ptr left,right;
 static inline uint64_t created=0,live=0,peak=0;
 Node(const Vec<D>&s_,const Mat<D>&tag_,bool d,Ptr l={},Ptr r={}):s(s_),tag(tag_),dirty(d),left(std::move(l)),right(std::move(r)){created++;live++;peak=std::max(peak,live);}
 ~Node(){live--;}
};
struct Persistent{
 int depth;std::vector<Ptr>zeros;
 explicit Persistent(uint32_t V){depth=0;while((uint64_t(1)<<depth)<V)depth++;zeros.resize(depth+1);zeros[0]=make(Vec<D>{});for(int d=1;d<=depth;d++)zeros[d]=make(Vec<D>{},zeros[d-1],zeros[d-1]);}
 Ptr make(const Vec<D>&v,Ptr l={},Ptr r={}){return std::make_shared<Node>(v,Mat<D>{},false,std::move(l),std::move(r));}
 Ptr apply(Ptr n,const Mat<D>&a,int dep){
  if(empty<D>(n->s))return zeros[dep];auto s=mv<D>(a,n->s);
  if(n.use_count()==1){n->s=s;if(dep){n->tag=n->dirty?mm<D>(a,n->tag):a;n->dirty=true;}return n;}
  if(dep==0)return make(s);return std::make_shared<Node>(s,n->dirty?mm<D>(a,n->tag):a,true,n->left,n->right);
 }
 Ptr apply(Ptr n,const Mat<D>&a){return apply(std::move(n),a,depth);}
 Vec<D> get(Ptr n,uint32_t idx)const{
  std::array<const Mat<D>*,64>tags;int count=0;const Node*cur=n.get();
  for(int d=depth;d>0;d--){if(cur->dirty)tags[count++]=&cur->tag;uint32_t b=uint32_t(1)<<(d-1);if(idx<b)cur=cur->left.get();else{idx-=b;cur=cur->right.get();}}
  auto value=cur->s;while(count)value=mv<D>(*tags[--count],value);return value;
 }
 Ptr set(Ptr n,uint32_t idx,const Vec<D>&v,int dep){
  if(dep==0){if(empty<D>(v))return zeros[0];if(n.use_count()>1)return make(v);n->s=v;n->dirty=false;return n;}
  if(n.use_count()>1)n=std::make_shared<Node>(n->s,n->tag,n->dirty,n->left,n->right);
  if(n->dirty){n->left=apply(std::move(n->left),n->tag,dep-1);n->right=apply(std::move(n->right),n->tag,dep-1);n->dirty=false;}
  uint32_t b=uint32_t(1)<<(dep-1);if(idx<b)n->left=set(std::move(n->left),idx,v,dep-1);else n->right=set(std::move(n->right),idx-b,v,dep-1);
  n->s=add<D>(n->left->s,n->right->s);return empty<D>(n->s)?zeros[dep]:n;
 }
 Ptr set(Ptr n,uint32_t idx,const Vec<D>&v){return set(std::move(n),idx,v,depth);}
};
struct TimeProducts{
 size_t N,count=0;std::vector<Mat<M>>a;
 explicit TimeProducts(size_t T){N=1;while(N<T)N*=2;a.assign(2*N,eye<M>());}
 void append(const Mat<M>&v){if(count==N)throw std::runtime_error("Time product capacity exceeded");size_t i=N+count++;a[i]=v;while(i>1){i/=2;a[i]=mm<M>(a[2*i+1],a[2*i]);}}
 Mat<M> range(size_t s,size_t t)const{
  if(s>t||t>count)throw std::runtime_error("Noncausal time-product query");
  size_t l=s+N,r=t+N;Mat<M>le=eye<M>(),ri=eye<M>();
  while(l<r){if(l&1)le=mm<M>(a[l++],le);if(r&1)ri=mm<M>(ri,a[--r]);l/=2;r/=2;}return mm<M>(ri,le);
 }
};
using Totals=std::array<Vec<M>,5>;
struct Owner{
 struct Bucket{Ptr row,col;size_t time=0;};
 Persistent st;Ptr A,B,C,P;Vec<M>Z{};TimeProducts g,a,b;std::vector<Bucket>bucket;std::vector<int>prev,next;std::vector<uint32_t>last;int head=-1;bool explicitInit;
 uint64_t rho=0,moves=0,touches=0;
 Owner(uint32_t V,uint32_t T,bool expl):st(V),A(st.zeros.back()),B(A),C(A),P(A),g(T),a(T),b(T),bucket(V),prev(V,-1),next(V,-1),last(V,0),explicitInit(expl){Z[0]=1;}
 void materialize(uint32_t x,size_t t){auto&u=bucket[x];if(u.time<t){auto gg=g.range(u.time,t);u.row=st.apply(std::move(u.row),block(gg,Mat<M>{},b.range(u.time,t)));u.col=st.apply(std::move(u.col),block(gg,Mat<M>{},a.range(u.time,t)));u.time=t;}touches++;}
 void touch(uint32_t x,uint32_t t){
  if(last[x]){if(prev[x]<0)head=next[x];else next[prev[x]]=next[x];if(next[x]>=0)prev[next[x]]=prev[x];}
  prev[x]=-1;next[x]=head;if(head>=0)prev[head]=int(x);head=int(x);last[x]=t;
 }
 Totals step(uint32_t x,uint32_t t,const Event&e){
  auto ax=top(st.get(A,x)),bx=top(st.get(B,x)),dx=top(st.get(C,x));auto&u=bucket[x];
  if(!u.row){
   if(!explicitInit){u.row=st.apply(B,lift());u.col=st.apply(A,lift());}
   else{u.row=st.zeros.back();u.col=st.zeros.back();for(uint32_t y=0;y<last.size();y++)if(y!=x&&last[y]){u.row=st.set(std::move(u.row),y,cat(Vec<M>{},top(st.get(B,y))));u.col=st.set(std::move(u.col),y,cat(Vec<M>{},top(st.get(A,y))));}}
   u.time=t-1;touches++;
  }else materialize(x,t-1);
  if(last[x])for(int yi=head;yi!=int(x);yi=next[yi]){
   if(yi<0)throw std::runtime_error("Broken recency chain");uint32_t y=uint32_t(yi);rho++;materialize(y,t-1);auto&v=bucket[y];
   auto yx=top(st.get(v.row,x)),xy=top(st.get(v.col,x));v.row=st.set(std::move(v.row),x,Vec<D>{});v.col=st.set(std::move(v.col),x,Vec<D>{});
   P=st.set(std::move(P),y,pack(add<M>(top(v.row->s),top(v.col->s))));
   u.row=st.set(std::move(u.row),y,cat(xy,top(st.get(B,y))));u.col=st.set(std::move(u.col),y,cat(yx,top(st.get(A,y))));moves+=2;
  }
  P=st.set(std::move(P),x,Vec<D>{});P=st.apply(std::move(P),embed(e[G0]));
  u.row=st.apply(std::move(u.row),block(e[G1],e[BD0],e[B0]));u.col=st.apply(std::move(u.col),block(e[G2],e[AD0],e[A0]));u.time=t;
  P=st.set(std::move(P),x,pack(add<M>(top(u.row->s),top(u.col->s))));
  auto aa=add<M>(mv<M>(e[A1],ax),mv<M>(e[ZA],Z));auto bb=add<M>(mv<M>(e[B1],bx),mv<M>(e[ZB],Z));
  auto dd=add<M>(add<M>(mv<M>(e[D1],dx),mv<M>(e[AD1],ax)),add<M>(mv<M>(e[BD1],bx),mv<M>(e[ZD],Z)));
  A=st.set(st.apply(st.set(std::move(A),x,Vec<D>{}),embed(e[A0])),x,pack(aa));
  B=st.set(st.apply(st.set(std::move(B),x,Vec<D>{}),embed(e[B0])),x,pack(bb));
  C=st.set(st.apply(st.set(std::move(C),x,Vec<D>{}),embed(e[D0])),x,pack(dd));Z=mv<M>(e[Z0],Z);
  g.append(e[G0]);a.append(e[A0]);b.append(e[B0]);touch(x,t);
  return {Z,top(A->s),top(B->s),top(C->s),top(P->s)};
 }
};

// Stable, mutable global-operator tree: explicit all-pairs baseline. Queries
// and point replacements are positive; it does not subtract old row totals.
struct FlatTree{
 struct Item{Vec<M>s{};Mat<M>tag{};bool dirty=false;};
 size_t N;int depth;std::vector<Item>a;
 explicit FlatTree(size_t leaves){N=1;depth=0;while(N<leaves){N*=2;depth++;}if(N>size_t(1)<<26)throw std::runtime_error("Baseline allocation cap exceeded");a.resize(2*N);}
 void apply(size_t i,const Mat<M>&v){if(empty<M>(a[i].s))return;a[i].s=mv<M>(v,a[i].s);a[i].tag=a[i].dirty?mm<M>(v,a[i].tag):v;a[i].dirty=true;}
 void all(const Mat<M>&v){apply(1,v);}
 Vec<M> get(size_t idx)const{size_t i=1;std::array<const Mat<M>*,64>tags;int count=0;for(int d=depth;d>0;d--){if(a[i].dirty)tags[count++]=&a[i].tag;size_t bit=size_t(1)<<(d-1);if(idx<bit)i*=2;else{idx-=bit;i=2*i+1;}}auto v=a[i].s;while(count)v=mv<M>(*tags[--count],v);return v;}
 void set(size_t idx,const Vec<M>&v){
  size_t i=1;std::vector<size_t>path;path.reserve(depth);
  for(int d=depth;d>0;d--){path.push_back(i);if(a[i].dirty){auto tag=a[i].tag;apply(2*i,tag);apply(2*i+1,tag);a[i].dirty=false;}size_t bit=size_t(1)<<(d-1);if(idx<bit)i*=2;else{idx-=bit;i=2*i+1;}}
  a[i].s=v;a[i].dirty=false;for(auto it=path.rbegin();it!=path.rend();it++){i=*it;a[i].s=add<M>(a[2*i].s,a[2*i+1].s);}
 }
 const Vec<M>&sum()const{return a[1].s;}
};
struct Flat{
 uint32_t V;FlatTree A,B,C,P;Vec<M>Z{};std::vector<uint32_t>seen;std::vector<bool>known;
 uint64_t pair_updates=0;
 Flat(uint32_t v):V(v),A(v),B(v),C(v),P(size_t(v)*v),known(v,false){Z[0]=1;}
 Totals step(uint32_t x,uint32_t,const Event&e){
  auto ax=A.get(x),bx=B.get(x),dx=C.get(x);std::vector<Vec<M>>row,col,as,bs;row.reserve(seen.size());col.reserve(seen.size());as.reserve(seen.size());bs.reserve(seen.size());
  for(auto y:seen){row.push_back(P.get(size_t(x)*V+y));col.push_back(P.get(size_t(y)*V+x));as.push_back(A.get(y));bs.push_back(B.get(y));}
  P.all(e[G0]);
  for(size_t i=0;i<seen.size();i++){auto y=seen[i];if(y==x)continue;P.set(size_t(x)*V+y,add<M>(mv<M>(e[G1],row[i]),mv<M>(e[BD0],bs[i])));P.set(size_t(y)*V+x,add<M>(mv<M>(e[G2],col[i]),mv<M>(e[AD0],as[i])));pair_updates+=2;}
  auto aa=add<M>(mv<M>(e[A1],ax),mv<M>(e[ZA],Z)),bb=add<M>(mv<M>(e[B1],bx),mv<M>(e[ZB],Z));
  auto dd=add<M>(add<M>(mv<M>(e[D1],dx),mv<M>(e[AD1],ax)),add<M>(mv<M>(e[BD1],bx),mv<M>(e[ZD],Z)));
  A.set(x,Vec<M>{});A.all(e[A0]);A.set(x,aa);B.set(x,Vec<M>{});B.all(e[B0]);B.set(x,bb);C.set(x,Vec<M>{});C.all(e[D0]);C.set(x,dd);Z=mv<M>(e[Z0],Z);
  if(!known[x]){known[x]=true;seen.push_back(x);}return {Z,A.sum(),B.sum(),C.sum(),P.sum()};
 }
};
int main(int argc,char**argv){
 try{
  if(argc!=3)throw std::runtime_error("Usage: binary METHOD FIXTURE");auto in=readInput(argv[2]);std::string method=argv[1];
  Totals totals{};std::array<long double,5*M>fingerprint{};uint64_t rho=0,moves=0,touches=0,pair_updates=0;
  auto start=std::chrono::steady_clock::now();
  if(method=="owner_persistent"||method=="owner_explicit"){
   Owner model(in.V,in.T,method=="owner_explicit");for(uint32_t i=0;i<in.T;i++){auto before=Node::created,rb=model.rho;totals=model.step(in.ids[i],i+1,in.events[i]);if(method=="owner_persistent"&&Node::created-before>64*(model.rho-rb+1)*(model.st.depth+1))throw std::runtime_error("Per-step path-copy allocation bound exceeded");for(int p=0;p<5;p++)for(int j=0;j<M;j++)fingerprint[p*M+j]+=totals[p][j]*((i%97)+1);}
   rho=model.rho;moves=model.moves;touches=model.touches;
  }else if(method=="flat_lazy"){
   Flat model(in.V);for(uint32_t i=0;i<in.T;i++){totals=model.step(in.ids[i],i+1,in.events[i]);for(int p=0;p<5;p++)for(int j=0;j<M;j++)fingerprint[p*M+j]+=totals[p][j]*((i%97)+1);}pair_updates=model.pair_updates;
  }else throw std::runtime_error("Unknown method");
  double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();rusage usage{};getrusage(RUSAGE_SELF,&usage);
  // ru_maxrss can inherit the Python fork parent's high-water floor on Linux.
  // VmHWM is this executable's post-exec high water, including fixture storage.
  uint64_t vmhwm=0;std::ifstream status("/proc/self/status");std::string line;
  while(std::getline(status,line))if(line.rfind("VmHWM:",0)==0){std::istringstream fields(line.substr(6));fields>>vmhwm;}
  std::cout<<std::setprecision(17)<<"{\"post_exec_peak_RSS_KiB\":"<<vmhwm<<",\"node_size_bytes\":"<<sizeof(Node)<<",";
  std::cout<<"\"method\":\""<<method<<"\",\"states\":"<<M<<",\"tokens\":"<<in.T<<",\"names\":"<<in.V<<",\"seconds\":"<<seconds<<",\"peak_RSS_KiB\":"<<usage.ru_maxrss<<",\"sum_rho\":"<<rho<<",\"ordered_pair_moves\":"<<moves<<",\"bucket_touches\":"<<touches<<",\"flat_pair_updates\":"<<pair_updates<<",\"nodes_created\":"<<Node::created<<",\"peak_live_nodes\":"<<Node::peak<<",\"totals\":[";
  bool first=true;for(auto v:totals)for(double x:v){if(!first)std::cout<<',';first=false;std::cout<<x;}std::cout<<"],\"prefix_fingerprint\":[";
  first=true;for(auto x:fingerprint){if(!first)std::cout<<',';first=false;std::cout<<double(x);}std::cout<<"]}\n";
  return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
