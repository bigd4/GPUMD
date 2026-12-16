// SPDX-License-Identifier: GPL-3.0-or-later
// Included by force/nep.cu. All weights and cutoff radii belong to this NEP.
#pragma once
#include <cstdlib>
#include <cstring>

namespace fastnep {
static const char* mode()
{
  const char* s = std::getenv("GPUMD_FASTNEP");
  return s ? s : std::getenv("GPUMD_NEP54");
}

static bool automatic()
{
  const char* s = mode();
  return s && (std::strcmp(s, "auto") == 0 || std::strcmp(s, "global") == 0);
}

static bool requested()
{
  const char* s = mode();
  return automatic() || (s && std::strcmp(s, "1") == 0);
}

static bool compatible(const NEP::ParaMB& p, const NEP::ANN& ann, int four, int five)
{
  if (p.version < 3 || p.version > 5 || p.model_type != 0 ||
      p.num_types < 1 || p.num_types > NUM_ELEMENTS ||
      p.n_max_radial < 0 || p.n_max_angular < 0 ||
      p.basis_size_radial < 0 || p.basis_size_radial >= MAX_NUM_N ||
      p.basis_size_angular < 0 || p.basis_size_angular >= MAX_NUM_N ||
      p.L_max < 1 || p.L_max > 8 || (four != 0 && four != 2) ||
      (four == 2 && p.L_max < 2) || (five != 0 && (five != 1 || four != 2)) ||
      ann.dim > MAX_DIM || p.dim_angular > MAX_DIM_ANGULAR || ann.num_neurons1 < 1)
    return false;
  for (int t = 0; t < p.num_types; ++t)
    if (!(p.rc_radial[t] > 0 && p.rc_angular[t] > 0)) return false;
  return true;
}

static __device__ __forceinline__ float cutoff(const float* rc, int t, int u)
{
  return (rc[t] + rc[u]) * 0.5f;
}

// Match find_neighbor_list_large_box, including ordering and strict cutoffs.
// Cache MIC vectors in radial order. The angular list can be much shorter.
static __global__ void filter(
  int N, NEP::ParaMB p, const int* type, Box box, const double* r,
  const int* count, const int* list, int* nr, int* lr, int* na, int* la,
  float* dx, float* dy, float* dz)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  double x = r[i], y = r[i+N], z = r[i+2*N];
  int n = 0, m = 0;
  for (int k = 0; k < count[i]; ++k) {
    int j = list[k*N+i];
    float u = r[j] - x, v = r[j+N] - y, w = r[j+2*N] - z;
    apply_mic(box, u, v, w);
    float r2 = u*u + v*v + w*w;
    float cr = cutoff(p.rc_radial, type[i], type[j]);
    if (r2 >= cr*cr) continue;
    float ca = cutoff(p.rc_angular, type[i], type[j]);
    if (n >= p.MN_radial || (r2 < ca*ca && m >= p.MN_angular)) {
      printf("FastNEP local neighbor capacity exceeded at atom %d (%d radial, %d angular)\n",
             i, n, m);
      __trap();
    }
    int e = (n++)*N+i;
    lr[e] = j;
    if (r2 < ca*ca) la[(m++)*N+i] = j;
    dx[e] = u;
    dy[e] = v;
    dz[e] = w;
  }
  nr[i] = n;
  na[i] = m;
}

struct Data {
  int N;
  const int *type, *count, *list;
  const float *dx, *dy, *dz, *coeff, *scale;
  float *mom, *q;
  double *energy, *force, *virial;
};

// Zero template extents use the file's actual dimensions. Only the angular
// order is needed at compile time for register-resident spherical harmonics.
// The optional fixed extents let nvcc unroll common Chebyshev contractions.
template<int L, int R = 0, int A = 0, int K = 0, bool Joint = false>
struct Layout {
  static constexpr int degree = L, moments = L*(L+2), group = L <= 4 ? 3 : 1;
  static constexpr int basis = K ? K : MAX_NUM_N;
  static constexpr int radial = R ? R : MAX_DIM;
  static constexpr bool joint = Joint;
  static constexpr int width = L <= 4 ? 16 : 8;
  int nr, na, kr, ka;

  explicit Layout(const NEP::ParaMB& p)
    : nr(p.n_max_radial+1), na(p.n_max_angular+1),
      kr(p.basis_size_radial+1), ka(p.basis_size_angular+1) {}

  __device__ int radial_count() const { return R ? R : nr; }
  __device__ int angular_count() const { return A ? A : na; }
  __device__ int radial_basis() const { return K ? K : kr; }
  __device__ int angular_basis() const { return K ? K : ka; }
};

// Use a separate radial block when the two orders or cutoffs differ.
template<class Shape>
static __device__ __forceinline__ void describe_radial(
  Data a, int i, const NEP::ParaMB& p, Shape shape)
{
  const int nr = shape.radial_count(), kr = shape.radial_basis();
  const int t = a.type[i];
  float q[Shape::radial] = {};
  for (int k = 0; k < a.count[i]; ++k) {
    int e = k*a.N+i, u = a.type[a.list[e]];
    const float* c = a.coeff + t*p.num_types + u;
    float x = a.dx[e], y = a.dy[e], z = a.dz[e];
    float d = sqrtf(x*x + y*y + z*z), fc, fn[Shape::basis];
    float rc = cutoff(p.rc_radial, t, u);
    find_fc(rc, 1.f/rc, d, fc);
    find_fn(kr-1, 1.f/rc, d, fc, fn);
    for (int n = 0; n < nr; ++n) {
      float g = 0;
      for (int h = 0; h < kr; ++h) g += c[(n*kr+h)*p.num_types_sq]*fn[h];
      q[n] += g;
    }
  }
  for (int n = 0; n < nr; ++n) a.q[n*a.N+i] = q[n]*a.scale[n];
}

template<class Shape>
static __global__ void describe(Data a, NEP::ParaMB p, Shape shape)
{
  constexpr int M = Shape::moments, G = Shape::group, L = Shape::degree;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int N = a.N;
  if (i >= N) return;
  const int t = a.type[i], first = G*blockIdx.y;
  const int na = shape.angular_count(), ka = shape.angular_basis();
  if (!Shape::joint && first >= na) {
    describe_radial(a, i, p, shape);
    return;
  }
  float s[G][M] = {}, radial[G] = {};
  for (int k = 0; k < a.count[i]; ++k) {
    int e = k*N+i, v = a.type[a.list[e]];
    const float* c = a.coeff + t*p.num_types + v;
    float x = a.dx[e], y = a.dy[e], z = a.dz[e];
    float rc = cutoff(p.rc_angular, t, v);
    float r2 = x*x + y*y + z*z;
    if (!Shape::joint && r2 >= rc*rc) continue;
    float d = sqrtf(r2), fc, fn[Shape::basis];
    find_fc(rc, 1.f/rc, d, fc);
    find_fn(ka-1, 1.f/rc, d, fc, fn);
    #pragma unroll
    for (int u = 0; u < G; ++u) {
      if (first+u >= na) continue;
      float gr = 0, ga = 0;
      for (int h = 0; h < ka; ++h) {
        int b = ((first+u)*ka+h)*p.num_types_sq;
        if (Shape::joint) gr += c[b]*fn[h];
        ga += c[p.num_c_radial+b]*fn[h];
      }
      if (Shape::joint) radial[u] += gr;
      accumulate_s(L, d, x, y, z, ga, s[u]);
    }
  }
  #pragma unroll
  for (int u = 0; u < G; ++u) {
    int n = first+u;
    if (n >= na) continue;
    float angular[L+2];
    find_q(L, p.num_L, 1, 0, s[u], angular);
    if (Shape::joint) a.q[n*N+i] = radial[u]*a.scale[n];
    #pragma unroll
    for (int l = 0; l < L+2; ++l) {
      if (l >= p.num_L) break;
      int k = shape.radial_count()+na*l+n;
      a.q[k*N+i] = angular[l]*a.scale[k];
    }
    #pragma unroll
    for (int h = 0; h < M; ++h) a.mom[(M*n+h)*N+i] = s[u][h];
  }
}

// Reuse Fp in place. The loader sets the per-type pointers, including the
// shared NEP3 weights. NEP5 adds the type-specific output bias.
template<int D>
static __global__ void network(Data a, NEP::ANN ann, int version)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.N) return;
  int t = a.type[i], dim = D ? D : ann.dim;
  float q[D ? D : MAX_DIM], grad[D ? D : MAX_DIM] = {}, energy = 0.f;
  for (int d = 0; d < dim; ++d) q[d] = a.q[d*a.N+i];
  if (version == 5)
    apply_ann_one_layer_nep5(dim, ann.num_neurons1, ann.w0[t], ann.b0[t], ann.w1[t],
                             ann.b1, q, energy, grad);
  else
    apply_ann_one_layer(dim, ann.num_neurons1, ann.w0[t], ann.b0[t], ann.w1[t],
                        ann.b1, q, energy, grad);
  a.energy[i] += energy;
  for (int d = 0; d < dim; ++d) a.q[d*a.N+i] = grad[d]*a.scale[d];
}

// Instantiate only the harmonics present in the moment array. Process
// degrees in ascending order to follow the reference force accumulation.
template<int L>
struct Harmonics {
  static __device__ __forceinline__ void gradient(const float* s, const float* g, float* out)
  {
    Harmonics<L-1>::gradient(s, g, out);
    calculate_s_one<L>(0, 1, g, s, out+(L*L-1));
  }
  static __device__ __forceinline__ void force(float inv, const float* u, const float* dir, float* f)
  {
    Harmonics<L-1>::force(inv, u, dir, f);
    accumulate_f12_one<L>(inv, 1.f, 0.f, u+(L*L-1), dir, f);
  }
};

template<>
struct Harmonics<0> {
  static __device__ void gradient(const float*, const float*, float*) {}
  static __device__ void force(float, const float*, const float*, float*) {}
};

// Differentiate each invariant once per center and order. GPUMD stores the
// cubic and quartic invariants after the quadratic ones.
template<int L>
static __device__ __forceinline__ void moment_gradient(
  const float* s, const float* g, int num_L, float* out)
{
  Harmonics<L>::gradient(s, g, out);
  if (L >= 2 && num_L > L) {
    float a=s[3], b=s[4], c=s[5], d=s[6], e=s[7];
    float v = g[L];
    out[3] += v*(3*C4B[0]*a*a + C4B[1]*(b*b+c*c) + C4B[2]*(d*d+e*e));
    out[4] += v*(2*C4B[1]*a*b - 2*C4B[3]*d*b + C4B[4]*c*e);
    out[5] += v*(2*C4B[1]*a*c + 2*C4B[3]*d*c + C4B[4]*b*e);
    out[6] += v*(2*C4B[2]*a*d + C4B[3]*(c*c-b*b));
    out[7] += v*(2*C4B[2]*a*e + C4B[4]*b*c);
  }
  if (num_L == L+2) {
    float a = s[0], b = s[1], c = s[2], r2 = b*b+c*c;
    float v = g[L+1];
    out[0] += v*(4*C5B[0]*a*a*a + 2*C5B[1]*a*r2);
    float k = v*(2*C5B[1]*a*a + 4*C5B[2]*r2);
    out[1] += k*b;
    out[2] += k*c;
  }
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
  __device__ __forceinline__ void edge(const Data&, int, const float* r, const float* f)
  {
    #pragma unroll
    for (int k=0;k<9;k++) tensor[k]-=double(r[k/3])*f[k%3];
  }
  __device__ __forceinline__ void finish(const Data& a)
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

// Keep the force arithmetic in the same compiled kernel for both modes.
// Separate instantiations can round FP32 contractions differently on sm_120.
// The choice of virial destination is uniform across the entire grid.
template<class Shape>
static __global__ void backward(Data a, NEP::ParaMB p, Shape shape, bool reduce)
{
  constexpr int W = Shape::width, B = 128/W, M = Shape::moments, L = Shape::degree;
  const int nr = shape.radial_count(), na = shape.angular_count();
  const int kr = shape.radial_basis(), ka = shape.angular_basis();
  extern __shared__ float shared[];
  float* dr = shared;
  float* sh = dr + nr*W;
  int x = threadIdx.x%W, y = threadIdx.x/W;
  int i = blockIdx.x*W+x, N = a.N;
  if (i < N) {
    for (int l = y; l < nr; l += B) dr[l*W+x] = a.q[l*N+i];
    for (int m = y; m < na; m += B) {
      float s[M], g[L+2] = {}, ds[M];
      #pragma unroll
      for (int h = 0; h < M; ++h) s[h] = a.mom[(M*m+h)*N+i];
      #pragma unroll
      for (int l = 0; l < L+2; ++l)
        if (l < p.num_L) g[l] = a.q[(nr+na*l+m)*N+i];
      moment_gradient<L>(s, g, p.num_L, ds);
      #pragma unroll
      for (int h = 0; h < M; ++h) sh[(m*M+h)*W+x] = ds[h];
    }
  }
  __syncthreads();
  Scaling total{};
  SiteVirial site;
  const int nb = i < N ? a.count[i] : 0;
  double fx=0., fy=0., fz=0.;
  for (int l = y; l < nb; l += B) {
    int e = l*N+i, j = a.list[e], t = a.type[i], u = a.type[j];
    const float* c = a.coeff + t*p.num_types + u;
    float X = a.dx[e], Y = a.dy[e], Z = a.dz[e];
    float r2 = X*X+Y*Y+Z*Z, d = sqrtf(r2), inv = 1.f/d;
    float fc, dfc, fn[Shape::basis], dfn[Shape::basis];
    float rc = cutoff(p.rc_radial, t, u);
    find_fc_and_fcp(rc, 1.f/rc, d, fc, dfc);
    find_fn_and_fnp(kr-1, 1.f/rc, d, fc, dfc, fn, dfn);
    float radial = 0;
    for (int m = 0; m < nr; ++m) {
      float dg = 0;
      for (int h = 0; h < kr; ++h) dg += c[(m*kr+h)*p.num_types_sq]*dfn[h];
      radial += dg*dr[m*W+x];
    }
    float dir[3] = {X*inv,Y*inv,Z*inv}, F[3];
    float ca = cutoff(p.rc_angular, t, u);
    if (Shape::joint || r2 < ca*ca) {
      if (!Shape::joint && (rc != ca || kr != ka)) {
        find_fc_and_fcp(ca, 1.f/ca, d, fc, dfc);
        find_fn_and_fnp(ka-1, 1.f/ca, d, fc, dfc, fn, dfn);
      }
      float U[M] = {}, V[M] = {};
      #pragma unroll 1
      for (int m = 0; m < na; ++m) {
        float g = 0, dg = 0;
        for (int h = 0; h < ka; ++h) {
          float w = c[p.num_c_radial+(m*ka+h)*p.num_types_sq];
          g += w*fn[h];
          dg += w*dfn[h];
        }
        #pragma unroll
        for (int h = 0; h < M; ++h) {
          float ds = sh[(m*M+h)*W+x];
          U[h] += ds*g;
          V[h] += ds*dg;
        }
      }
      float angular[M] = {};
      accumulate_s(L, d, X, Y, Z, 1.f, angular);
      #pragma unroll
      for (int h = 0; h < M; ++h) radial += V[h]*angular[h];
      for (int h = 0; h < 3; ++h) F[h] = dir[h]*radial;
      Harmonics<L>::force(inv, U, dir, F);
    } else {
      for (int h = 0; h < 3; ++h) F[h] = dir[h]*radial;
    }
    fx += F[0]; fy += F[1]; fz += F[2];
    atomicAdd(a.force+j, -double(F[0]));
    atomicAdd(a.force+N+j, -double(F[1]));
    atomicAdd(a.force+2*N+j, -double(F[2]));
    float r[3] = {X,Y,Z};
    if (reduce)
      total.edge(a, j, r, F);
    else
      site.edge(a, j, r, F);
  }
  if (i < N) {
    atomicAdd(a.force+i, fx);
    atomicAdd(a.force+N+i, fy);
    atomicAdd(a.force+2*N+i, fz);
  }
  if (reduce) total.finish(a);
}

template<class Shape>
static void launch(Data a, const NEP::ParaMB& p, const NEP::ANN& ann, bool reduce)
{
  const Shape shape(p);
  const int groups = (shape.na+Shape::group-1)/Shape::group + !Shape::joint;
  describe<<<dim3((a.N+63)/64, groups), 64>>>(a, p, shape);
  GPU_CHECK_KERNEL
  const int blocks = (a.N+127)/128;
  if (ann.dim == 54)
    network<54><<<blocks, 128>>>(a, ann, p.version);
  else if (ann.dim == 56)
    network<56><<<blocks, 128>>>(a, ann, p.version);
  else
    network<0><<<blocks, 128>>>(a, ann, p.version);
  GPU_CHECK_KERNEL
  // With dim_angular <= 90 and dim <= 103, at most 16*(103+5*90)
  // or 8*(103+9*90) floats are needed, below 48 KiB including reduction.
  const int W = Shape::width, grid = (a.N+W-1)/W;
  const int bytes = sizeof(float)*W*(shape.nr + shape.na*Shape::moments);
  backward<Shape><<<grid, 128, bytes>>>(a, p, shape, reduce);
  GPU_CHECK_KERNEL
}

static void evaluate(Data a, const NEP::ParaMB& p, const NEP::ANN& ann, bool reduce)
{
  // Common shapes get compile-time unrolling, independent of type count,
  // absolute radii, ANN width, or the presence of higher-body invariants.
  if (p.L_max == 4 && p.n_max_angular == 8 && p.basis_size_radial == p.basis_size_angular) {
    if (p.n_max_radial == 8 && p.basis_size_radial == 8) {
      bool joint = true;
      for (int t = 0; t < p.num_types; ++t) joint &= p.rc_radial[t] == p.rc_angular[t];
      if (joint) return launch<Layout<4,9,9,9,true>>(a, p, ann, reduce);
    }
    if (p.n_max_radial == 10 && p.basis_size_radial == 12)
      return launch<Layout<4,11,9,13>>(a, p, ann, reduce);
  }
  switch (p.L_max) {
    case 1: return launch<Layout<1>>(a, p, ann, reduce);
    case 2: return launch<Layout<2>>(a, p, ann, reduce);
    case 3: return launch<Layout<3>>(a, p, ann, reduce);
    case 4: return launch<Layout<4>>(a, p, ann, reduce);
    case 5: return launch<Layout<5>>(a, p, ann, reduce);
    case 6: return launch<Layout<6>>(a, p, ann, reduce);
    case 7: return launch<Layout<7>>(a, p, ann, reduce);
    case 8: return launch<Layout<8>>(a, p, ann, reduce);
  }
}
} // namespace fastnep
