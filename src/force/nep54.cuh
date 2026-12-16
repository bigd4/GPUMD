// SPDX-License-Identifier: GPL-3.0-or-later
// Included by force/nep.cu. GPU-only specialization for the 54-50-1 model.
// The coefficient arrays and all geometry come from the current NEP instance.
#pragma once
#include <cstdlib>
#include <cstring>

namespace nep54 {
static bool automatic()
{
  const char* s = std::getenv("GPUMD_NEP54");
  return s && (std::strcmp(s, "auto") == 0 || std::strcmp(s, "global") == 0);
}

static bool requested()
{
  const char* s = std::getenv("GPUMD_NEP54");
  return automatic() || (s && std::strcmp(s, "1") == 0);
}

static bool compatible(const NEP::ParaMB& p, const NEP::ANN& a, const NEP::ZBL& z,
                       int four_body, int five_body)
{
  return p.version == 4 && p.model_type == 0 && !z.enabled && p.num_types == 2 &&
    p.rc_radial[0] == 5.f && p.rc_radial[1] == 5.f &&
    p.rc_angular[0] == 5.f && p.rc_angular[1] == 5.f &&
    p.n_max_radial == 8 && p.n_max_angular == 8 &&
    p.basis_size_radial == 8 && p.basis_size_angular == 8 &&
    p.L_max == 4 && p.num_L == 5 && four_body == 2 && five_body == 0 &&
    p.num_c_radial == 324 && a.dim == 54 && a.num_neurons1 == 50 && a.num_para == 6249;
}

// Same global list, float MIC and strict cutoff as find_neighbor_list_large_box.
// The two local lists coincide. Keep both for other GPUMD consumers. The fused
// backward pass frees the three original partial-force buffers for scratch.
static __global__ void filter(
  int N, int cap, Box box, const double* r, const int* count, const int* list,
  int* nr, int* lr, int* na, int* la, float* dx, float* dy, float* dz)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  double x = r[i], y = r[i+N], z = r[i+2*N];
  int n = 0;
  for (int k = 0; k < count[i]; ++k) {
    int j = list[k*N+i];
    float u = r[j] - x, v = r[j+N] - y, w = r[j+2*N] - z;
    apply_mic(box, u, v, w);
    if (u*u + v*v + w*w >= 25.f) continue;
    if (n >= cap) {
      printf("NEP54 local neighbor capacity exceeded at atom %d (limit %d)\n", i, cap);
      __trap();
    }
    int e = (n++)*N+i;
    lr[e] = la[e] = j;
    dx[e] = u;
    dy[e] = v;
    dz[e] = w;
  }
  nr[i] = na[i] = n;
}

struct Data {
  int N;
  const int *type, *count, *list;
  const float *dx, *dy, *dz, *coeff, *scale;
  float *mom, *q;
  double *energy, *force, *virial;
};

// Three adjacent orders share the same radial basis and directions.
static __global__ void describe(Data a)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int N = a.N;
  if (i >= N) return;
  const int t = a.type[i], first = 3*blockIdx.y;
  float s[3][24] = {}, radial[3] = {};
  for (int k = 0; k < a.count[i]; ++k) {
    int e = k*N+i;
    int pair = 2*t + a.type[a.list[e]];
    float x = a.dx[e], y = a.dy[e], z = a.dz[e];
    float d = sqrtf(x*x + y*y + z*z), fc, fn[9];
    find_fc(5.f, .2f, d, fc);
    find_fn(8, .2f, d, fc, fn);
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
      float gr = 0, ga = 0;
      #pragma unroll
      for (int h = 0; h < 9; ++h) {
        int b = 36*(first+u) + 4*h + pair;
        gr += a.coeff[b]*fn[h];
        ga += a.coeff[b+324]*fn[h];
      }
      radial[u] += gr;
      accumulate_s(4, d, x, y, z, ga, s[u]);
    }
  }
  #pragma unroll
  for (int u = 0; u < 3; ++u) {
    int n = first+u;
    float angular[5];
    find_q(4, 5, 1, 0, s[u], angular);
    a.q[n*N+i] = radial[u]*a.scale[n];
    #pragma unroll
    for (int l = 0; l < 5; ++l) {
      int k = 9+9*l+n;
      a.q[k*N+i] = angular[l]*a.scale[k];
    }
    #pragma unroll
    for (int h = 0; h < 24; ++h) a.mom[(24*n+h)*N+i] = s[u][h];
  }
}

// Reuse Fp in place. A single thread owns all 54 values of an atom.
static __global__ void network(Data a, NEP::ANN ann)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.N) return;
  int t = a.type[i];
  float q[54], grad[54] = {}, energy = 0.f;
  #pragma unroll
  for (int d = 0; d < 54; ++d) q[d] = a.q[d*a.N+i];
  apply_ann_one_layer(54, 50, ann.w0[t], ann.b0[t], ann.w1[t], ann.b1, q, energy, grad);
  a.energy[i] += energy;
  #pragma unroll
  for (int d = 0; d < 54; ++d) a.q[d*a.N+i] = grad[d]*a.scale[d];
}

// Differentiate the four quadratic invariants and the cubic l=2 invariant
// once per center and radial order, before visiting any directed edge.
static __device__ __forceinline__ void moment_gradient(const float* s, const float* g, float* out)
{
  calculate_s_one<1>(0, 1, g, s, out);
  calculate_s_one<2>(0, 1, g, s, out+3);
  calculate_s_one<3>(0, 1, g, s, out+8);
  calculate_s_one<4>(0, 1, g, s, out+15);
  float a=s[3], b=s[4], c=s[5], d=s[6], e=s[7];
  out[3] += g[4]*(3*C4B[0]*a*a + C4B[1]*(b*b+c*c) + C4B[2]*(d*d+e*e));
  out[4] += g[4]*(2*C4B[1]*a*b - 2*C4B[3]*d*b + C4B[4]*c*e);
  out[5] += g[4]*(2*C4B[1]*a*c + 2*C4B[3]*d*c + C4B[4]*b*e);
  out[6] += g[4]*(2*C4B[2]*a*d + C4B[3]*(c*c-b*b));
  out[7] += g[4]*(2*C4B[2]*a*e + C4B[4]*b*c);
}

// Per-atom mode preserves GPUMD ownership and component order.
struct SiteVirial {
  __device__ __forceinline__ void edge(const Data& a, int j, const float* r, const float* f)
  {
    constexpr int order[9] = {0,3,4,6,1,5,7,8,2};
    #pragma unroll
    for (int h = 0; h < 9; ++h)
      atomicAdd(a.virial + a.N*order[h]+j, -double(r[h/3])*f[h%3]);
  }
  __device__ __forceinline__ void finish(const Data&) {}
};

// Total-only strain derivative at identity. The MIC displacement includes
// the periodic image. Reduce in FP64. No force or stress from a previous
// step is reused. On total-only steps the existing nine planes act as
// reduction scratch. Each block adds one partial sum per component to a
// unique slot. GPUMD's existing thermo/output reductions finish the sum.
// Using += preserves other potentials and sampling biases. This layout must
// never reach a reader that needs individual atom contributions.
static __device__ __forceinline__ double warp_sum(double v)
{
  #pragma unroll
  for (int j=16;j>0;j/=2) v+=__shfl_down_sync(0xffffffff,v,j);
  return v;
}
struct Scaling {
  double tensor[9];
  __device__ __forceinline__ void edge(const nep54::Data&, int, const float* r, const float* f)
  {
    #pragma unroll
    for (int k=0;k<9;k++) tensor[k]-=double(r[k/3])*f[k%3];
  }
  __device__ __forceinline__ void finish(const nep54::Data& a)
  {
    // All lanes participate including those beyond the last atom.
    __shared__ double warp[4][9];
    const int tid=threadIdx.x;
    #pragma unroll
    for (int k=0;k<9;k++) {
      double value=warp_sum(tensor[k]);
      if (tid%32==0) warp[tid/32][k]=value;
    }
    __syncthreads();
    if (tid<9) {
      double s=0;
      #pragma unroll
      for(int w=0;w<4;w++) s+=warp[w][tid];
      constexpr int order[9] = {0,3,4,6,1,5,7,8,2};
      a.virial[a.N * order[tid] + blockIdx.x] += s;
    }
  }
};

template<class Virial>
static __global__ void backward(Data a)
{
  constexpr int W=16, B=8;
  __shared__ float sh[9][24][W], dr[9][W];
  int x = threadIdx.x%W, y = threadIdx.x/W;
  int i = blockIdx.x*W+x, N = a.N;
  if (i < N) {
    for (int l = y; l < 9; l += B) dr[l][x] = a.q[l*N+i];
    for (int m = y; m < 9; m += B) {
      float s[24], g[5], ds[24];
      #pragma unroll
      for (int h = 0; h < 24; ++h) s[h] = a.mom[(24*m+h)*N+i];
      #pragma unroll
      for (int l = 0; l < 5; ++l) g[l] = a.q[(9+9*l+m)*N+i];
      moment_gradient(s, g, ds);
      #pragma unroll
      for (int h = 0; h < 24; ++h) sh[m][h][x] = ds[h];
    }
  }
  __syncthreads();
  Virial virial{};
  const int nb = i < N ? a.count[i] : 0;
  double fx=0., fy=0., fz=0.;
  for (int l = y; l < nb; l += B) {
    int e = l*N+i, j = a.list[e], p = 2*a.type[i]+a.type[j];
    float X = a.dx[e], Y = a.dy[e], Z = a.dz[e];
    float d = sqrtf(X*X+Y*Y+Z*Z), inv = 1.f/d, fc, dfc, fn[9], dfn[9];
    find_fc_and_fcp(5.f, .2f, d, fc, dfc);
    find_fn_and_fnp(8, .2f, d, fc, dfc, fn, dfn);
    float radial = 0;
    #pragma unroll
    for (int m = 0; m < 9; ++m) {
      float dg = 0;
      #pragma unroll
      for (int h = 0; h < 9; ++h) dg += a.coeff[36*m+4*h+p]*dfn[h];
      radial += dg*dr[m][x];
    }
    float U[24] = {}, V[24] = {};
    #pragma unroll 1
    for (int m = 0; m < 9; ++m) {
      float g = 0, dg = 0;
      #pragma unroll
      for (int h = 0; h < 9; ++h) {
        float c = a.coeff[324+36*m+4*h+p];
        g += c*fn[h];
        dg += c*dfn[h];
      }
      #pragma unroll
      for (int h = 0; h < 24; ++h) {
        float ds = sh[m][h][x];
        U[h] += ds*g;
        V[h] += ds*dg;
      }
    }
    float dir[3] = {X*inv,Y*inv,Z*inv}, angular[24] = {};
    accumulate_s(4, d, X, Y, Z, 1.f, angular);
    #pragma unroll
    for (int h = 0; h < 24; ++h) radial += V[h]*angular[h];
    float F[3] = {dir[0]*radial,dir[1]*radial,dir[2]*radial};
    accumulate_f12_one<1>(inv, 1.f, 0.f, U,    dir, F);
    accumulate_f12_one<2>(inv, 1.f, 0.f, U+3,  dir, F);
    accumulate_f12_one<3>(inv, 1.f, 0.f, U+8,  dir, F);
    accumulate_f12_one<4>(inv, 1.f, 0.f, U+15, dir, F);
    fx += F[0]; fy += F[1]; fz += F[2];
    atomicAdd(a.force+j, -double(F[0]));
    atomicAdd(a.force+N+j, -double(F[1]));
    atomicAdd(a.force+2*N+j, -double(F[2]));
    float r[3] = {X,Y,Z};
    virial.edge(a, j, r, F);
  }
  if (i < N) {
    atomicAdd(a.force+i, fx);
    atomicAdd(a.force+N+i, fy);
    atomicAdd(a.force+2*N+i, fz);
  }
  virial.finish(a);
}
} // namespace nep54
