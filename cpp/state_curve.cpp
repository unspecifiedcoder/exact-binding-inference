// Ravi: current-event-only inference memory measurement at fixedV.
#define EXACT_BINDINGS_NO_MAIN
#include "stream.cpp"

int main(int argc,char**argv){
 try{
  if(argc!=4)throw std::runtime_error("Usage: state_curve METHOD V T");
  std::string method=argv[1];uint32_t V=std::stoul(argv[2]),T=std::stoul(argv[3]);
  if(!V||V>256||T>1048576||T<V)throw std::runtime_error("Outside protocol resource bounds");
  std::array<Event,3>events{};
  for(int k=0;k<3;k++){
   auto&e=events[k];e[Z0]=eye<M>();
   for(auto key:{ZA,ZB,ZD,AD0,AD1,BD0,BD1}){e[key]=eye<M>();for(auto&x:e[key])x*=.01;}
   Mat<M>base{};
   for(int j=0;j<M;j++){double sum=0;for(int i=0;i<M;i++){base[i*M+j]=1+((i+2)*(j+3)*(k+1)+k)%11;sum+=base[i*M+j];}for(int i=0;i<M;i++)base[i*M+j]=.3*base[i*M+j]/sum+(i==j?.7:0.);}
   for(auto key:{A0,A1,B0,B1,D0,D1,G0,G1,G2})e[key]=base;
  }
  Totals totals{};std::array<long double,5*M>fingerprint{};uint64_t rho=0;
  auto start=std::chrono::steady_clock::now();
  auto accumulate=[&](uint32_t i){for(int p=0;p<5;p++)for(int j=0;j<M;j++)fingerprint[p*M+j]+=totals[p][j]*((i%97)+1);};
  if(method=="stream_owner"){
   StreamingOwner model(V,false);for(uint32_t i=0;i<T;i++){totals=model.step(i%V,i+1,events[i%3]);accumulate(i);}rho=model.rho;
  }else if(method=="time_owner"){
   Owner model(V,T,false);for(uint32_t i=0;i<T;i++){totals=model.step(i%V,i+1,events[i%3]);accumulate(i);}rho=model.rho;
  }else throw std::runtime_error("Unknown method");
  auto seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();uint64_t hwm=0;std::ifstream f("/proc/self/status");std::string line;
  while(std::getline(f,line))if(line.rfind("VmHWM:",0)==0){std::istringstream s(line.substr(6));s>>hwm;}
  std::cout<<std::setprecision(17)<<"{\"method\":\""<<method<<"\",\"names\":"<<V<<",\"tokens\":"<<T<<",\"seconds\":"<<seconds<<",\"peak_RSS_KiB\":"<<hwm<<",\"peak_live_inner_nodes\":"<<Node::peak<<",\"sum_rho\":"<<rho<<",\"input_buffer_bytes\":0,\"totals\":[";
  bool first=true;for(auto v:totals)for(double x:v){if(!first)std::cout<<',';first=false;std::cout<<x;}std::cout<<"],\"prefix_fingerprint\":[";
  first=true;for(auto x:fingerprint){if(!first)std::cout<<',';first=false;std::cout<<double(x);}std::cout<<"]}\n";return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
