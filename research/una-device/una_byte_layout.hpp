#pragma once
// Research-only host layout for the Strata UNA pre-sampling hook.
// Exact token-byte mapping and checkpoint identities are attested by the caller.
// Never reinterpret token IDs as bytes; never pass a GPU pointer to a CPU ABI.
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>

namespace strata::una {
inline bool sha256_id(const std::string& s) {
    return s.size()==64 && std::all_of(s.begin(),s.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');});
}
struct ByteLayout {
    // Groups -1 = nonordinary; ordinary group 0..255. CSR includes specials
    // as group 256 so the GPU reducer can detect invalid special logits too.
    std::vector<int16_t> groups;
    std::array<int32_t,258> offsets{};
    std::vector<int32_t> members;
    std::string model_sha,codec_sha;
    ByteLayout(std::vector<int16_t> g,std::string model,std::string codec)
        :groups(std::move(g)),model_sha(std::move(model)),codec_sha(std::move(codec)) {
        if(groups.empty()||groups.size()>1000000||!sha256_id(model_sha)||!sha256_id(codec_sha))
            throw std::invalid_argument("Invalid UNA binding");
        for(int k:groups){if(k< -1||k>255)throw std::invalid_argument("Invalid byte group");++offsets[(k<0?256:k)+1];}
        for(size_t i=1;i<offsets.size();++i)offsets[i]+=offsets[i-1];
        auto cursor=offsets;members.resize(groups.size());
        for(size_t i=0;i<groups.size();++i)members[cursor[groups[i]<0?256:groups[i]]++]=static_cast<int32_t>(i);
    }
    bool compatible(const std::string& model,const std::string& codec,size_t n)const noexcept {
        return model==model_sha&&codec==codec_sha&&n==groups.size();
    }
};
// Validated host fallback only. Input is host FP32 logits before penalties/top-k.
// No mutation on invalid input, unauthorized request, or any nonfinite correction.
// This materializes the correction from an independently validated UNA plan;
// it does not load or train a neural bank itself.
inline bool apply_host(std::vector<float>& owned_logits,const ByteLayout& binding,
                       const std::array<float,256>& correction,const std::string& model,
                       const std::string& codec,bool authorized) {
    if(!authorized)return false;
    if(!binding.compatible(model,codec,owned_logits.size()))throw std::invalid_argument("UNA binding mismatch");
    if(!std::all_of(correction.begin(),correction.end(),[](float x){return std::isfinite(x);}))throw std::invalid_argument("Invalid UNA correction");
    for(float x:owned_logits)if(std::isnan(x)||x==std::numeric_limits<float>::infinity())return false;
    for(size_t i=0;i<owned_logits.size();++i){int k=binding.groups[i];if(k< -1||k>255)throw std::invalid_argument("Corrupt UNA binding");}
    for(size_t i=0;i<owned_logits.size();++i){int k=binding.groups[i];if(k>=0&&std::isfinite(owned_logits[i]))owned_logits[i]+=correction[k];}
    return true;
}
} // namespace strata::una
