// variable_filling_reference.h -- Stage 3 variable-filling reference system.
// Header-only, C++17, no external dependencies, ASCII only.
// Build driver:
// cp variable_filling_reference.h vf.cpp
// c++ -O2 -std=c++17 -DVARIABLE_FILLING_REFERENCE_MAIN vf.cpp -o vf
// ./vf
// Conventions: H = -t sum_{i<j},s (cdag_is c_js + h.c.) + U sum_i n_i_up n_i_dn
// t = 1 (energy unit), eps_i = 0, t > 0, each unordered pair once.
// Family A = complete graph K_M: acceptance anchor, exactly solvable,
// single aligned pair mode, pair form exact.
// Family B = ring C_M: coordination-fixed discriminator, multi-mode covalent
// block, pair form approximate. C_2 == single-bond dimer, C_3 == K_3.
#ifndef VARIABLE_FILLING_REFERENCE_H
#define VARIABLE_FILLING_REFERENCE_H
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
namespace vfref {
static const double PI = 3.14159265358979323846;
static const double INF = HUGE_VAL;
enum class Geo { Complete, Ring, Chain };
inline const char* gname(Geo g) {
return g == Geo::Complete ? "K" : (g == Geo::Ring ? "C" : "P");
}
inline int pc(uint32_t x) { int n = 0; while (x) { x &= x - 1; ++n; } return n; }
// Edges: complete = all i<j once; ring = M edges (M>=3), one edge for M=2;
// chain = M-1 edges (diagnostics only).
inline std::vector<std::pair<int,int> > bonds(int M, Geo g) {
std::vector<std::pair<int,int> > b;
if (g == Geo::Complete) {
for (int i = 0; i < M; ++i) for (int j = i + 1; j < M; ++j) b.push_back(std::make_pair(i, j));
} else if (g == Geo::Ring) {
if (M == 2) b.push_back(std::make_pair(0, 1));
else for (int i = 0; i < M; ++i) b.push_back(std::make_pair(i, (i + 1) % M));
} else {
for (int i = 0; i + 1 < M; ++i) b.push_back(std::make_pair(i, i + 1));
}
return b;
}
// Dense symmetric Jacobi eigensolver. Eigenvectors are the columns of v.
inline void jacobi(std::vector<std::vector<double> > a,
std::vector<double>& d,
std::vector<std::vector<double> >& v) {
int n = (int)a.size();
v.assign(n, std::vector<double>(n, 0.0));
for (int i = 0; i < n; ++i) v[i][i] = 1.0;
for (int sweep = 0; sweep < 200; ++sweep) {
double off = 0.0;
for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) off += a[i][j] * a[i][j];
if (off < 1e-28) break;
for (int p = 0; p < n; ++p) for (int q = p + 1; q < n; ++q) {
double apq = a[p][q];
if (std::fabs(apq) < 1e-300) continue;
double th = (a[q][q] - a[p][p]) / (2.0 * apq);
double t = (th >= 0 ? 1.0 : -1.0) / (std::fabs(th) + std::sqrt(th * th + 1.0));
double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
for (int k = 0; k < n; ++k) {
double x = a[k][p], y = a[k][q];
a[k][p] = c * x - s * y; a[k][q] = s * x + c * y;
}
for (int k = 0; k < n; ++k) {
double x = a[p][k], y = a[q][k];
a[p][k] = c * x - s * y; a[q][k] = s * x + c * y;
}
for (int k = 0; k < n; ++k) {
double x = v[k][p], y = v[k][q];
v[k][p] = c * x - s * y; v[k][q] = s * x + c * y;
}
}
}
d.resize(n);
for (int i = 0; i < n; ++i) d[i] = a[i][i];
}
inline int imin(const std::vector<double>& d) {
return (int)(std::min_element(d.begin(), d.end()) - d.begin());
}
// Fock sector. Spin-orbital index p = i + s*M, s = 0 up, s = 1 down.
struct Basis {
int M, nup, ndn;
std::vector<uint32_t> st;
std::vector<int> idx;
};
inline Basis make_basis(int M, int nup, int ndn, bool covalent_only) {
Basis b; b.M = M; b.nup = nup; b.ndn = ndn;
b.idx.assign((size_t)1 << (2 * M), -1);
uint32_t up = (1u << M) - 1u;
for (uint32_t m = 0; m < (1u << (2 * M)); ++m) {
if (pc(m & up) != nup || pc(m >> M) != ndn) continue;
if (covalent_only && ((m & up) & (m >> M))) continue;
b.idx[m] = (int)b.st.size();
b.st.push_back(m);
}
return b;
}
// Apply cdag_p c_q. Returns new mask or -1; sg is the fermionic sign.
inline int cdag_c(uint32_t m, int p, int q, double& sg) {
if (!((m >> q) & 1u)) return -1;
if ((m >> p) & 1u) return -1;
uint32_t m1 = m & ~(1u << q);
int s1 = pc(m1 & ((1u << q) - 1u));
int s2 = pc(m1 & ((1u << p) - 1u));
sg = ((s1 + s2) & 1) ? -1.0 : 1.0;
return (int)(m1 | (1u << p));
}
inline std::vector<std::vector<double> > build_H(const Basis& b, Geo g,
double t, double U) {
int n = (int)b.st.size(), M = b.M;
std::vector<std::vector<double> > H(n, std::vector<double>(n, 0.0));
std::vector<std::pair<int,int> > B = bonds(b.M, g);
uint32_t up = (1u << b.M) - 1u;
for (int a = 0; a < n; ++a) {
uint32_t m = b.st[a];
H[a][a] += U * (double)pc((m & up) & (m >> M));
for (size_t e = 0; e < B.size(); ++e) for (int s = 0; s < 2; ++s) {
int i = B[e].first + s * b.M, j = B[e].second + s * b.M;
double sg;
int r = cdag_c(m, i, j, sg);
if (r >= 0) { int c = b.idx[r]; if (c >= 0) H[c][a] += -t * sg; }
r = cdag_c(m, j, i, sg);
if (r >= 0) { int c = b.idx[r]; if (c >= 0) H[c][a] += -t * sg; }
}
}
return H;
}
struct Obs {
double E, docc, S2;
std::vector<std::vector<std::vector<double> > > P; // P[spin][i][j], per-spin 1-RDM
Obs() : E(0), docc(0), S2(0) {}
};
inline Obs observables(const Basis& b, const std::vector<std::vector<double> >& v,
int which) {
int n = (int)b.st.size(), M = b.M;
Obs o;
o.P.assign(2, std::vector<std::vector<double> >(M, std::vector<double>(M, 0.0)));
std::vector<double> amp(n);
for (int a = 0; a < n; ++a) amp[a] = v[a][which];
uint32_t up = (1u << M) - 1u;
for (int a = 0; a < n; ++a) {
uint32_t m = b.st[a];
double w = amp[a] * amp[a];
o.docc += w * (double)pc((m & up) & (m >> M));
for (int s = 0; s < 2; ++s) for (int i = 0; i < M; ++i)
if ((m >> (i + s * M)) & 1u) o.P[s][i][i] += w;
for (int s = 0; s < 2; ++s) for (int i = 0; i < M; ++i) for (int j = 0; j < M; ++j) {
if (i == j) continue;
double sg;
int r = cdag_c(m, i + s * M, j + s * M, sg);
if (r >= 0) { int c = b.idx[r]; if (c >= 0) o.P[s][i][j] += amp[c] * amp[a] * sg; }
}
}
// <S^2> in the S_z = 0 sector equals ||S^+ psi||^2.
std::vector<double> sp((size_t)1 << (2 * M), 0.0);
for (int a = 0; a < n; ++a) for (int i = 0; i < M; ++i) {
double sg;
int r = cdag_c(b.st[a], i, i + M, sg);
if (r >= 0) sp[r] += sg * amp[a];
}
for (size_t k = 0; k < sp.size(); ++k) o.S2 += sp[k] * sp[k];
return o;
}
// projected = true solves the U = infinity limit exactly (no double occupancy).
inline Obs solve(int M, Geo g, double t, double U, int N, bool projected = false) {
Basis b = make_basis(M, N / 2, N / 2, projected);
std::vector<std::vector<double> > H = build_H(b, g, t, projected ? 0.0 : U);
std::vector<double> d; std::vector<std::vector<double> > v;
jacobi(H, d, v);
int k = imin(d);
double emin = d[k];
// The U = infinity, M = 2 projected point is degenerate (singlet/triplet).
// Resolve the ground multiplet by the spin operator and take the S = 0 branch.
std::vector<int> deg;
double sc = std::max(1.0, std::fabs(emin));
for (int i = 0; i < (int)d.size(); ++i)
if (std::fabs(d[i] - emin) <= 1e-10 * sc) deg.push_back(i);
if (deg.size() > 1) {
int gsz = (int)deg.size();
size_t nfull = (size_t)1 << (2 * M);
std::vector<std::vector<double> > sp(gsz, std::vector<double>(nfull, 0.0));
for (int q = 0; q < gsz; ++q) {
for (int a = 0; a < (int)b.st.size(); ++a) {
double amp = v[a][deg[q]];
if (std::fabs(amp) < 1e-15) continue;
for (int i = 0; i < M; ++i) {
double sg;
int r = cdag_c(b.st[a], i, i + M, sg);
if (r >= 0) sp[q][r] += sg * amp;
}
}
}
std::vector<std::vector<double> > S2(gsz, std::vector<double>(gsz, 0.0));
for (int q = 0; q < gsz; ++q) for (int r = 0; r < gsz; ++r) {
double val = 0.0;
for (size_t z = 0; z < nfull; ++z) val += sp[q][z] * sp[r][z];
S2[q][r] = val;
}
std::vector<double> es; std::vector<std::vector<double> > us;
jacobi(S2, es, us);
int qmin = imin(es);
std::vector<double> col(b.st.size(), 0.0);
for (int q = 0; q < gsz; ++q)
for (int a = 0; a < (int)b.st.size(); ++a) col[a] += us[q][qmin] * v[a][deg[q]];
for (int a = 0; a < (int)b.st.size(); ++a) v[a][k] = col[a];
}
Obs o = observables(b, v, k);
o.E = emin;
return o;
}
inline double lowest(const std::vector<std::vector<double> >& H) {
std::vector<double> d; std::vector<std::vector<double> > v;
jacobi(H, d, v);
return *std::min_element(d.begin(), d.end());
}
// Independent analytic sector matrices, ground-state symmetry sector only.
// K_M: basis (|S>, |D>). C_M: basis (|S_1> .. |S_dmax>, |D>), dmax = M/2.
// covalent_only = true returns the particle-pair block C alone.
inline std::vector<std::vector<double> > sector_H(int M, Geo g, double t,
double U, bool covalent_only) {
std::vector<std::vector<double> > H;
if (g == Geo::Complete) {
double a = -2.0 * t * (M - 2);
double D = -2.0 * t * std::sqrt((double)(M - 1));
if (covalent_only) { H.assign(1, std::vector<double>(1, a)); return H; }
H.assign(2, std::vector<double>(2, 0.0));
H[0][0] = a; H[0][1] = D; H[1][0] = D; H[1][1] = U;
return H;
}
if (g == Geo::Ring) {
if (M == 2) {
if (covalent_only) { H.assign(1, std::vector<double>(1, 0.0)); return H; }
H.assign(2, std::vector<double>(2, 0.0));
H[0][0] = 0.0; H[0][1] = -2.0 * t; H[1][0] = -2.0 * t; H[1][1] = U;
return H;
}
int dmax = M / 2, n = dmax + (covalent_only ? 0 : 1);
H.assign(n, std::vector<double>(n, 0.0));
for (int d = 1; d < dmax; ++d) {
double val = -2.0 * t;
if (M % 2 == 0 && d + 1 == dmax) val = -2.0 * std::sqrt(2.0) * t;
H[d - 1][d] = val; H[d][d - 1] = val;
}
if (M % 2 == 1) H[dmax - 1][dmax - 1] = -2.0 * t;
if (!covalent_only) {
H[dmax][dmax] = U;
H[dmax][0] = -2.0 * std::sqrt(2.0) * t;
H[0][dmax] = H[dmax][0];
}
return H;
}
return H;
}
// Closed forms for family A.
struct An { double a, D, Del, sig, mu, E, ET, docc, PAA, PAB, nu_raw; };
inline An analytic_K(int M, double t, double u) {
An r; double m = (double)M;
r.a = -2.0 * t * (m - 2);
r.D = 2.0 * t * std::sqrt(m - 1);
r.Del = u * t + 2.0 * t * (m - 2);
r.sig = r.Del / (2.0 * r.D);
r.mu = (r.a + u * t) / 2.0;
double R = std::hypot(r.Del, 2.0 * r.D);
r.E = r.mu - 0.5 * R;
r.ET = -t * (m - 2);
r.docc = 0.5 * (1.0 - r.Del / R);
r.PAA = 1.0 / m;
r.PAB = (m - 2) * (1.0 + r.Del / R) / (2.0 * m * (m - 1)) + 4.0 * t / (m * R);
r.nu_raw = (1.0 + m * m * r.PAB * r.PAB) / (2.0 * m);
return r;
}
inline double f_pair(double s) { return s - std::sqrt(1.0 + s * s); }
// Effective single-mode extraction from the exact pair (E, a, docc).
inline bool extract_pair(double E, double a, double d,
double& sig, double& D, double& Del) {
if (d <= 1e-14 || d >= 1.0 - 1e-14) return false;
sig = (1.0 - 2.0 * d) / (2.0 * std::sqrt(d * (1.0 - d)));
D = (E - a) / f_pair(sig);
Del = 2.0 * D * sig;
return true;
}
struct Fill { double pAA, T, Q, nu_raw, nu_sym, L_nom, L_raw; };
inline Fill fillings(const std::vector<std::vector<double> >& P, int M) {
int n = M;
double p = 0.0, q = 0.0, qp = 0.0;
for (int A = 0; A < n; ++A) {
p += P[A][A];
double qA = 0.0, qAph = 0.0;
for (int B = 0; B < n; ++B) {
if (B == A) continue; // Q_A excludes B = A
double b2 = P[A][B] * P[A][B];
qA += b2 * P[B][B];
qAph += b2 * (1.0 - P[B][B]);
}
q += qA; qp += qAph;
}
p /= n; q /= n; qp /= n;
Fill f;
f.pAA = p; f.T = p - p * p; f.Q = q;
double T = (f.T > 1e-14) ? f.T : 1.0;
f.nu_raw = (f.T > 1e-14) ? 0.5 * (p + q / T) : p;
double nu_ph = (f.T > 1e-14) ? 0.5 * ((1.0 - p) + qp / T) : (1.0 - p);
f.nu_sym = 0.5 * (f.nu_raw + 1.0 - nu_ph);
f.L_nom = 0.0; f.L_raw = 0.0;
double y1 = 4.0 * p * (1.0 - p), y2 = 4.0 * f.nu_raw * (1.0 - f.nu_raw);
if (y1 > 0) f.L_nom = std::pow(y1, 0.25);
if (y2 > 0) f.L_raw = std::pow(y2, 0.25);
return f;
}
// Primary grid: 21 compact points x = k/20, u = x/(1-x), k=20 -> infinity (-1),
// plus 6 supplemental points. Sorted, deterministic.
inline std::vector<double> u_grid() {
std::vector<double> g;
for (int k = 0; k <= 20; ++k) {
double x = k / 20.0;
g.push_back(k == 20 ? -1.0 : x / (1.0 - x));
}
const double extra[6] = {0.001, 0.01, 0.1, 10.0, 100.0, 1000.0};
for (int i = 0; i < 6; ++i) g.push_back(extra[i]);
std::sort(g.begin(), g.end());
return g; // -1 sorts first; it is the infinity row, handled explicitly
}
inline std::vector<double> sigma_grid() {
const double s[9] = {0.9, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0};
return std::vector<double>(s, s + 9);
}
struct Tol {
double an, sec, sym, tri, ext, ph, pf, s2, lim;
Tol() : an(0), sec(0), sym(0), tri(0), ext(0), ph(0), pf(0), s2(0), lim(0) {}
};
inline void row(FILE* fp, Geo g, int M, double u, double t, Tol& T) {
bool inf = (u < 0.0);
double uu = inf ? 0.0 : u;
Obs o = solve(M, g, t, uu * t, 2, inf);
Obs co = solve(M, g, t, 0.0, 2, true);
double a = co.E;
std::vector<std::vector<double> > Hs = inf
? sector_H(M, g, t, 0.0, true)
: sector_H(M, g, t, uu * t, false);
double Es = Hs.empty() ? std::nan("") : lowest(Hs);
bool isK = (g == Geo::Complete);
An an = analytic_K(M, t, inf ? 1e300 : uu);
double Ean = isK ? (inf ? -2.0 * t * (M - 2) : an.E) : std::nan("");
double sig = std::nan(""), D = std::nan(""), Del = std::nan("");
bool ok = extract_pair(o.E, a, o.docc, sig, D, Del);
if (!ok && isK && inf) { sig = INF; D = an.D; Del = INF; }
// Pair form: single aligned mode inside the ground-state symmetry sector.
std::vector<std::vector<double> > C = sector_H(M, g, t, 0.0, true);
double apf = C.empty() ? std::nan("") : C[0][0];
double Dpf;
if (isK) Dpf = 2.0 * t * std::sqrt((double)(M - 1));
else if (g == Geo::Ring) Dpf = (M == 2) ? 2.0 * t : 2.0 * std::sqrt(2.0) * t;
else Dpf = std::nan("");
double Epf = std::nan("");
if (std::isfinite(apf) && std::isfinite(Dpf) && !inf) {
double sp = (uu * t - apf) / (2.0 * Dpf);
Epf = apf + Dpf * f_pair(sp);
}
// Triplet control from the S_z = 1 sector (free spinless fermions).
Basis bt = make_basis(M, 2, 0, false);
std::vector<std::vector<double> > Ht = build_H(bt, g, t, 0.0);
double ET = lowest(Ht);
double ETth = isK ? -t * (M - 2) : -2.0 * t * (1.0 + std::cos(2.0 * PI / M));
Fill f = fillings(o.P[0], M);
double nu = 1.0 / M;
double Fa = std::sqrt(4.0 * nu * (1.0 - nu));
double Ebps = (o.E - a) / M;
double Fe = inf ? std::nan("") : Ebps / f_pair(uu / 4.0);
double Cc = (std::isfinite(Fe) && Fa > 0) ? (Fe / Fa) * (Fe / Fa) : std::nan("");
char ubuf[64];
if (inf) std::snprintf(ubuf, sizeof(ubuf), "inf");
else std::snprintf(ubuf, sizeof(ubuf), "%.15g", uu);
std::fprintf(fp,
"%s,%d,2,%.15g,%s,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,"
"%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g\n",
gname(g), M, nu, ubuf, inf ? INF : uu / 4.0, sig, a, D, Del,
o.E, Epf, std::fabs(Epf - o.E), Ean, ET, o.docc, f.pAA, o.P[0][0][1],
f.T, f.Q, f.nu_raw, f.nu_sym, f.L_nom, Ebps, Fe, Fa, Cc);
if (isK && !inf) T.an = std::max(T.an, std::fabs(o.E - an.E));
if (isK && inf) T.lim = std::max(T.lim, std::fabs(o.E + 2.0 * t * (M - 2)));
if (std::isfinite(Es)) T.sec = std::max(T.sec, std::fabs(o.E - Es));
T.sym = std::max(T.sym, std::fabs(f.pAA - nu));
if (isK) T.sym = std::max(T.sym, std::fabs(o.P[0][0][1] - an.PAB));
T.tri = std::max(T.tri, std::fabs(ET - ETth));
T.s2 = std::max(T.s2, o.S2);
if (ok && isK && !inf && o.docc > 1e-8) {
T.ext = std::max(T.ext, std::fabs(D - an.D));
T.ext = std::max(T.ext, std::fabs(sig - an.sig));
}
if (isK && !inf) T.pf = std::max(T.pf, std::fabs(Epf - o.E));
}
inline void tables() {
const char* hdr =
"family,M,N,nu,u,sigma_dimer,sigma_eff,a,D_eff,Delta_eff,E_exact,E_pairform,"
"err_pairform,E_analytic,E_triplet,docc,P_AA,P_AB_nn,T_A,Q_A,nu_A_raw,nu_A_sym,"
"L_nom,Ebind_per_site,F_eff,F_ansatz,C_corr\n";
Tol T;
double t = 1.0;
std::vector<double> G = u_grid();
const Geo fams[2] = {Geo::Complete, Geo::Ring};
for (int k = 0; k < 2; ++k) {
Geo g = fams[k];
std::string fn = std::string("variable_filling_") + gname(g) + ".csv";
FILE* fp = std::fopen(fn.c_str(), "w");
if (!fp) { std::printf("cannot open %s\n", fn.c_str()); continue; }
std::fprintf(fp, "%s", hdr);
for (int M = 2; M <= 6; ++M)
for (size_t i = 0; i < G.size(); ++i) row(fp, g, M, G[i], t, T);
std::fclose(fp);
}
FILE* fp = std::fopen("variable_filling_iso_sigma.csv", "w");
std::fprintf(fp, "%s", hdr);
std::vector<double> S = sigma_grid();
for (int M = 2; M <= 6; ++M) for (size_t i = 0; i < S.size(); ++i) {
double u = 4.0 * std::sqrt((double)(M - 1)) * S[i] - 2.0 * (M - 2);
if (u >= 0.0) row(fp, Geo::Complete, M, u, t, T);
}
std::fclose(fp);
fp = std::fopen("variable_filling_ph.csv", "w");
std::fprintf(fp, "family,M,N_lo,N_hi,u,E_lo,E_hi,dE_expected,dE_actual,err\n");
const int evenM[3] = {2, 4, 6};
for (int k = 0; k < 3; ++k) {
int M = evenM[k];
for (size_t i = 0; i < G.size(); ++i) {
if (G[i] < 0.0) continue;
double u = G[i];
double lo = solve(M, Geo::Ring, t, u * t, 2).E;
double hi = solve(M, Geo::Ring, t, u * t, 2 * M - 2).E;
double ex = (M - 2) * u * t, ac = hi - lo, e = ac - ex;
T.ph = std::max(T.ph, std::fabs(e));
std::fprintf(fp, "C,%d,2,%d,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g\n",
M, 2 * M - 2, u, lo, hi, ex, ac, e);
}
}
std::fclose(fp);
std::printf("CHECKS analytic=%.3e sector=%.3e symmetry=%.3e triplet=%.3e "
"extraction=%.3e PH=%.3e pairformK=%.3e S2=%.3e inflimit=%.3e\n",
T.an, T.sec, T.sym, T.tri, T.ext, T.ph, T.pf, T.s2, T.lim);
bool pass = (T.an < 1e-10 && T.sec < 1e-10 && T.sym < 1e-12 && T.tri < 1e-10 &&
T.ext < 1e-8 && T.ph < 1e-10 && T.pf < 1e-12 && T.s2 < 1e-10 &&
T.lim < 1e-10);
std::printf("ACCEPTANCE: %s\n", pass ? "PASS" : "FAIL");
}
} // namespace vfref
#ifdef VARIABLE_FILLING_REFERENCE_MAIN
int main() { vfref::tables(); return 0; }
#endif
#endif // VARIABLE_FILLING_REFERENCE_H
