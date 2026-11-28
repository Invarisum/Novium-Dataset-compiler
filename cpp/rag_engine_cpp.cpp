#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <array>
#include <unordered_set>
#include <unordered_map>
#include <thread>
#include <future>
#include <mutex>

namespace py = pybind11;

// --- minimal SHA256 (public domain) ---
// adapted from https://github.com/B-Con/crypto-algorithms
typedef struct {
  uint8_t data[64];
  uint32_t datalen;
  uint64_t bitlen;
  uint32_t state[8];
} SHA256_CTX;

#define ROTLEFT(a,b) (((a) << (b)) | ((a) >> (32-(b))))
#define ROTRIGHT(a,b) (((a) >> (b)) | ((a) << (32-(b))))
#define CH(x,y,z) (((x) & (y)) ^ (~(x) & (z)))
#define MAJ(x,y,z) (((x) & (y)) ^ ((x) & (z)) ^ ((y) & (z)))
#define EP0(x) (ROTRIGHT(x,2) ^ ROTRIGHT(x,13) ^ ROTRIGHT(x,22))
#define EP1(x) (ROTRIGHT(x,6) ^ ROTRIGHT(x,11) ^ ROTRIGHT(x,25))
#define SIG0(x) (ROTRIGHT(x,7) ^ ROTRIGHT(x,18) ^ ((x) >> 3))
#define SIG1(x) (ROTRIGHT(x,17) ^ ROTRIGHT(x,19) ^ ((x) >> 10))

static const uint32_t k[64] = {
  0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
  0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
  0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
  0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
  0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
  0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

static void sha256_transform(SHA256_CTX *ctx, const uint8_t data[]) {
  uint32_t a,b,c,d,e,f,g,h,i,j,t1,t2,m[64];
  for (i=0,j=0; i<16; ++i, j+=4) m[i]=(data[j]<<24)|(data[j+1]<<16)|(data[j+2]<<8)|(data[j+3]);
  for (; i<64; ++i) m[i]=SIG1(m[i-2])+m[i-7]+SIG0(m[i-15])+m[i-16];
  a=ctx->state[0]; b=ctx->state[1]; c=ctx->state[2]; d=ctx->state[3];
  e=ctx->state[4]; f=ctx->state[5]; g=ctx->state[6]; h=ctx->state[7];
  for (i=0;i<64;++i){ t1=h+EP1(e)+CH(e,f,g)+k[i]+m[i]; t2=EP0(a)+MAJ(a,b,c); h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2; }
  ctx->state[0]+=a; ctx->state[1]+=b; ctx->state[2]+=c; ctx->state[3]+=d;
  ctx->state[4]+=e; ctx->state[5]+=f; ctx->state[6]+=g; ctx->state[7]+=h;
}
static void sha256_init(SHA256_CTX *ctx){
  ctx->datalen=0; ctx->bitlen=0;
  ctx->state[0]=0x6a09e667; ctx->state[1]=0xbb67ae85; ctx->state[2]=0x3c6ef372; ctx->state[3]=0xa54ff53a;
  ctx->state[4]=0x510e527f; ctx->state[5]=0x9b05688c; ctx->state[6]=0x1f83d9ab; ctx->state[7]=0x5be0cd19;
}
static void sha256_update(SHA256_CTX *ctx, const uint8_t data[], size_t len){
  for (size_t i=0;i<len;++i){
    ctx->data[ctx->datalen]=data[i]; ctx->datalen++;
    if(ctx->datalen==64){ sha256_transform(ctx, ctx->data); ctx->bitlen+=512; ctx->datalen=0; }
  }
}
static void sha256_final(SHA256_CTX *ctx, uint8_t hash[]){
  uint32_t i=ctx->datalen;
  if (ctx->datalen<56){ ctx->data[i++]=0x80; while(i<56) ctx->data[i++]=0x00; }
  else { ctx->data[i++]=0x80; while(i<64) ctx->data[i++]=0x00; sha256_transform(ctx, ctx->data); memset(ctx->data,0,56); }
  ctx->bitlen+=ctx->datalen*8;
  ctx->data[63]=ctx->bitlen; ctx->data[62]=ctx->bitlen>>8; ctx->data[61]=ctx->bitlen>>16; ctx->data[60]=ctx->bitlen>>24;
  ctx->data[59]=ctx->bitlen>>32; ctx->data[58]=ctx->bitlen>>40; ctx->data[57]=ctx->bitlen>>48; ctx->data[56]=ctx->bitlen>>56;
  sha256_transform(ctx, ctx->data);
  for (i=0;i<4;++i){ for(uint32_t j=0;j<8;++j){ hash[i+(j*4)]=(ctx->state[j]>>(24-i*8)) & 0xff; }}
}

static std::string sha256_hex(const std::string &s){
  SHA256_CTX ctx; sha256_init(&ctx); sha256_update(&ctx, (const uint8_t*)s.data(), s.size());
  uint8_t hash[32]; sha256_final(&ctx, hash);
  char out[65]; for(int i=0;i<32;++i) sprintf(out+i*2, "%02x", hash[i]); out[64]=0;
  return std::string(out);
}
static std::string sha256_file_cpp(const std::string &path){
  std::ifstream f(path, std::ios::binary);
  if(!f) return sha256_hex(path);
  SHA256_CTX ctx; sha256_init(&ctx);
  char buf[8192];
  while(f.read(buf, sizeof(buf)) || f.gcount()){
    sha256_update(&ctx, (const uint8_t*)buf, f.gcount());
  }
  uint8_t hash[32]; sha256_final(&ctx, hash);
  char out[65]; for(int i=0;i<32;++i) sprintf(out+i*2, "%02x", hash[i]); out[64]=0;
  return std::string(out,16);
}

// --- clean_text (C++ fast) ---
static std::string clean_text_cpp(const std::string &input){
  if(input.empty()) return "";
  std::string s;
  s.reserve(input.size());
  for(char c: input){
    if(c=='\r') s.push_back('\n');
    else if((unsigned char)c < 32 && c!='\n' && c!='\t') {} // strip control except \n\t
    else s.push_back(c);
  }
  // collapse \n{3,} -> \n\n
  std::string out; out.reserve(s.size());
  int nl=0;
  for(size_t i=0;i<s.size();){
    if(s[i]=='\n'){ nl++; size_t j=i; while(j<s.size() && s[j]=='\n') j++; int cnt=j-i;
      if(cnt>=3) out += "\n\n"; else for(int k=0;k<cnt;++k) out.push_back('\n');
      i=j; continue;
    } else {
      // collapse [ \t]+ -> " "
      if(s[i]==' ' || s[i]=='\t'){
        size_t j=i; while(j<s.size() && (s[j]==' '||s[j]=='\t')) j++;
        out.push_back(' ');
        i=j; continue;
      }
    }
    out.push_back(s[i]); ++i;
  }
  // " +\n" -> "\n"
  std::string out2; out2.reserve(out.size());
  for(size_t i=0;i<out.size();++i){
    if(out[i]==' ' && i+1<out.size() && out[i+1]=='\n') continue;
    out2.push_back(out[i]);
  }
  // smart quotes -> ascii
  // trim
  size_t start=0; while(start<out2.size() && isspace((unsigned char)out2[start])) start++;
  size_t end=out2.size(); while(end>start && isspace((unsigned char)out2[end-1])) end--;
  return out2.substr(start, end-start);
}

static int estimate_tokens_cpp(const std::string &s){
  return std::max(1, (int)s.size()/4);
}

// --- chunking (recursive) ---
static std::vector<std::string> chunk_recursive(const std::string &text, int chunk_size, int overlap){
  if((int)text.size() <= chunk_size) return {text};
  std::vector<std::string> seps = {"\n\n", "\n", ". ", " "};
  for(auto &sep: seps){
    if(text.find(sep) != std::string::npos){
      // split
      std::vector<std::string> pieces;
      size_t pos=0, found;
      while((found=text.find(sep, pos)) != std::string::npos){
        pieces.push_back(text.substr(pos, found-pos));
        pos=found+sep.size();
        if(sep==" " || sep==". ") pieces.back()+=sep;
        else if(sep=="\n" || sep=="\n\n") { /* sep kept via join logic */ if(pieces.back().size()>0) {} }
      }
      pieces.push_back(text.substr(pos));
      // For \n\n and \n we need to re-add sep between pieces
      if(sep=="\n\n" || sep=="\n"){
        for(size_t i=0;i+1<pieces.size();++i) pieces[i]+=sep;
        // remove last added sep duplication? already
      }
      std::vector<std::string> chunks;
      std::string cur;
      for(size_t i=0;i<pieces.size();++i){
        std::string add = pieces[i];
        if((int)(cur.size()+add.size()) <= chunk_size){
          cur += add;
        } else {
          if(!cur.empty()){
            // trim
            size_t a=0; while(a<cur.size() && isspace((unsigned char)cur[a])) a++;
            size_t b=cur.size(); while(b>a && isspace((unsigned char)cur[b-1])) b--;
            if(b>a) chunks.push_back(cur.substr(a,b-a));
            if(overlap>0 && !chunks.empty()){
              std::string tail = cur.substr(cur.size() > (size_t)overlap ? cur.size()-overlap : 0);
              cur = tail + add;
            } else cur = add;
          } else {
            if((int)add.size() > chunk_size){
              for(size_t j=0;j<add.size(); j+= chunk_size - overlap){
                std::string c = add.substr(j, chunk_size);
                size_t a=0; while(a<c.size() && isspace((unsigned char)c[a])) a++;
                size_t b=c.size(); while(b>a && isspace((unsigned char)c[b-1])) b--;
                if(b>a) chunks.push_back(c.substr(a,b-a));
              }
              cur="";
            } else cur=add;
          }
        }
      }
      if(!cur.empty()){
        size_t a=0; while(a<cur.size() && isspace((unsigned char)cur[a])) a++;
        size_t b=cur.size(); while(b>a && isspace((unsigned char)cur[b-1])) b--;
        if(b>a) chunks.push_back(cur.substr(a,b-a));
      }
      // recurse large chunks
      std::vector<std::string> final;
      for(auto &c: chunks){
        if((int)c.size() > (int)(chunk_size*1.3)) {
          auto sub = chunk_recursive(c, chunk_size, overlap);
          final.insert(final.end(), sub.begin(), sub.end());
        } else final.push_back(c);
      }
      return final;
    }
  }
  std::vector<std::string> out;
  for(size_t i=0;i<text.size(); i+= chunk_size - overlap){
    out.push_back(text.substr(i, chunk_size));
  }
  return out;
}

// --- dedup indices ---
static std::vector<int> dedup_indices(const std::vector<std::string> &texts){
  std::vector<int> keep;
  std::unordered_set<std::string> seen;
  seen.reserve(texts.size()*2);
  for(size_t i=0;i<texts.size();++i){
    std::string h = sha256_hex(texts[i]).substr(0,16);
    if(seen.find(h)==seen.end()){ seen.insert(h); keep.push_back((int)i); }
  }
  return keep;
}

static std::unordered_map<std::string, std::string> batch_file_hash(const std::vector<std::string> &paths){
  std::unordered_map<std::string, std::string> out;
  std::mutex mu;
  unsigned nthreads = std::min<size_t>(std::thread::hardware_concurrency() ? std::thread::hardware_concurrency() : 4, paths.size());
  if(nthreads==0) nthreads=1;
  std::vector<std::future<void>> futs;
  size_t chunk = (paths.size()+nthreads-1)/nthreads;
  for(unsigned t=0; t<nthreads; ++t){
    size_t start=t*chunk, end=std::min(start+chunk, paths.size());
    futs.push_back(std::async(std::launch::async, [&out,&mu,&paths,start,end](){
      for(size_t i=start;i<end;++i){
        std::string h = sha256_file_cpp(paths[i]);
        std::lock_guard<std::mutex> lk(mu);
        out[paths[i]] = h;
      }
    }));
  }
  for(auto &f: futs) f.wait();
  return out;
}

static std::vector<std::string> batch_clean(const std::vector<std::string> &texts){
  std::vector<std::string> out; out.reserve(texts.size());
  for(auto &t: texts) out.push_back(clean_text_cpp(t));
  return out;
}

static std::vector<std::string> chunk_token_cpp(const std::string &text, int chunk_size, int overlap){
  int target = chunk_size/4, ov = overlap/4;
  if((int)text.size()/4 <= target) return {text};
  // split sentences
  std::vector<std::string> sents;
  size_t pos=0;
  for(size_t i=0;i<text.size();++i){
    if(text[i]=='.' || text[i]=='!' || text[i]=='?'){
      if(i+1<text.size() && text[i+1]==' '){
        sents.push_back(text.substr(pos, i+1-pos));
        pos=i+2; i++;
      }
    }
  }
  if(pos<text.size()) sents.push_back(text.substr(pos));
  if(sents.empty()) sents.push_back(text);
  std::vector<std::string> chunks;
  std::string cur; int cur_tok=0;
  for(auto &sent: sents){
    int st = (int)sent.size()/4;
    if(st<=0) st=1;
    if(cur_tok + st <= target){
      if(!cur.empty()) cur += " ";
      cur += sent; cur_tok += st;
    } else {
      if(!cur.empty()) chunks.push_back(cur);
      if(ov>0 && !cur.empty()){
        int ol_chars = ov*4;
        std::string tail = cur.size() > (size_t)ol_chars ? cur.substr(cur.size()-ol_chars) : cur;
        size_t sp = tail.find(' ');
        if(sp!=std::string::npos) tail = tail.substr(sp+1);
        cur = tail + " " + sent;
        cur_tok = (int)cur.size()/4;
      } else { cur = sent; cur_tok = st; }
      if(cur_tok > target){
        for(size_t j=0;j<sent.size(); j+= chunk_size - overlap){
          chunks.push_back(sent.substr(j, chunk_size));
        }
        cur=""; cur_tok=0;
      }
    }
  }
  if(!cur.empty()) chunks.push_back(cur);
  // trim
  for(auto &c: chunks){ size_t a=0; while(a<c.size() && isspace((unsigned char)c[a])) a++; size_t b=c.size(); while(b>a && isspace((unsigned char)c[b-1])) b--; c=c.substr(a,b-a); }
  return chunks;
}

PYBIND11_MODULE(rag_engine_cpp, m){
  m.doc() = "RAG engine C++ accelerations v2";
  m.def("clean_text", &clean_text_cpp, "Fast clean_text");
  m.def("batch_clean", &batch_clean, "Batch clean");
  m.def("file_hash", &sha256_file_cpp, "SHA256 file (16 hex)");
  m.def("batch_file_hash", &batch_file_hash, "Parallel file hashes");
  m.def("content_hash", [](const std::string &s){ return sha256_hex(s).substr(0,16); }, "content hash");
  m.def("sha256", &sha256_hex, "full sha256");
  m.def("estimate_tokens", &estimate_tokens_cpp, "est tokens");
  m.def("chunk_recursive", &chunk_recursive, py::arg("text"), py::arg("chunk_size")=800, py::arg("overlap")=150, "recursive chunk");
  m.def("chunk_token", &chunk_token_cpp, py::arg("text"), py::arg("chunk_size")=800, py::arg("overlap")=150, "token chunk C++");
  m.def("dedup_indices", &dedup_indices, "indices of unique texts");
  m.def("version", [](){ return std::string("2.0.0-cpp16.1-parallel"); });
  m.def("threads", [](){ return (int)(std::thread::hardware_concurrency()); });
}
