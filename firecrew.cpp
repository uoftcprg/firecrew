#include <fcntl.h>
#include <getopt.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static void say(const char* format, ...) {
	va_list arguments;

	va_start(arguments, format);
	fputs("firecrew: ", stderr);
	vfprintf(stderr, format, arguments);
	fputc('\n', stderr);
	va_end(arguments);
}

[[noreturn]] static void die(const char* format, ...) {
	va_list arguments;

	va_start(arguments, format);
	fputs("firecrew: ", stderr);
	vfprintf(stderr, format, arguments);
	fputc('\n', stderr);
	va_end(arguments);
	exit(1);
}

static double now() {
	auto t = std::chrono::steady_clock::now().time_since_epoch();

	return std::chrono::duration<double>(t).count();
}

struct Text {
	const char* begin = nullptr;
	const char* end = nullptr;
	size_t size = 0;
	std::vector<char> buffer;

	explicit Text(const char* path) {
		if (!strcmp(path, "-")) {
			char chunk[1 << 16];
			size_t k;

			while ((k = fread(chunk, 1, sizeof chunk, stdin)) > 0)
				buffer.insert(buffer.end(), chunk, chunk + k);

			begin = buffer.data();
			end = begin + buffer.size();

			return;
		}

		int fd = open(path, O_RDONLY);
		struct stat s;

		if (fd < 0 || fstat(fd, &s))
			die("cannot open %s", path);

		size = s.st_size;

		if (size) {
			void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);

			if (p == MAP_FAILED)
				die("cannot map %s", path);

			madvise(p, size, MADV_SEQUENTIAL);
			begin = (const char*)p;
			end = begin + size;
		}

		close(fd);
	}

	~Text() {
		if (size)
			munmap((void*)begin, size);
	}
};

static bool blank(char c) {
	return c == ' ' || c == '\t' || c == '\r';
}

static const char* skip(const char* p, const char* end) {
	while (p < end && blank(*p))
		++p;

	return p;
}

static const char* token(const char* p, const char* end) {
	while (p < end && !blank(*p) && *p != '\n')
		++p;

	return p;
}

static const char* next_line(const char* p, const char* end) {
	p = (const char*)memchr(p, '\n', end - p);

	return p ? p + 1 : end;
}

static void integers(const char*& p, const char* end, std::vector<long>& v) {
	v.clear();

	while (true) {
		p = skip(p, end);

		if (p >= end || *p == '\n')
			break;

		const char* q = token(p, end);
		long x = 0;
		auto r = std::from_chars(p, q, x);

		if (r.ec != std::errc() || r.ptr != q)
			die("bad integer %.*s", (int)(q - p), p);

		v.push_back(x);
		p = q;
	}

	if (p < end)
		++p;
}

static bool real(const char* p, const char* q, double& x) {
	if (p < q && *p == '+')
		++p;

	auto r = std::from_chars(p, q, x);

	return r.ec == std::errc() && r.ptr == q;
}

static bool natural(const char* p, const char* q, uint32_t& x) {
	auto r = std::from_chars(p, q, x);

	return r.ec == std::errc() && r.ptr == q;
}

struct Team {
	int J = 0;
	int S = 0;
	int R = 0;
	std::vector<int> up;
	std::vector<int> first;
	std::vector<int> act;
	std::vector<int> owner;
	std::vector<int> rfirst;
	std::vector<int> rseq;
};

struct Matrix {
	std::vector<int64_t> start;
	std::vector<int> index;
	std::vector<double> value;
};

struct Game {
	Team team[2];
	Matrix payoff[2];
	int64_t U = 0;
};

static void load_team(Team& T, int t, const char*& p, const char* end) {
	std::vector<long> v;

	T.up.resize(T.J);
	T.first = {0};
	T.owner.assign(T.S + 1, -1);

	for (int j = 0; j < T.J; ++j) {
		integers(p, end, v);

		if (v.size() < 3 || v.back() != 0 || v[0] < 0 || v[0] > T.S)
			die("team %d: bad decision point %d", t + 1, j + 1);

		T.up[j] = v[0];

		for (size_t k = 1; k + 1 < v.size(); ++k) {
			long a = v[k];

			if (a < 1 || a > T.S || T.owner[a] >= 0)
				die("team %d: bad sequence %ld", t + 1, a);

			T.owner[a] = j;
			T.act.push_back(a);
		}

		T.first.push_back(T.act.size());
	}

	for (int s = 1; s <= T.S; ++s)
		if (T.owner[s] < 0)
			die("team %d: sequence %d has no decision point", t + 1, s);

	T.rfirst = {0};

	for (int r = 0; r < T.R; ++r) {
		integers(p, end, v);

		if (v.empty() || v.back() != 0)
			die("team %d: bad realization %d", t + 1, r + 1);

		for (size_t k = 0; k + 1 < v.size(); ++k) {
			if (v[k] < 1 || v[k] > T.S)
				die("team %d: bad realization %d", t + 1, r + 1);

			T.rseq.push_back(v[k]);
		}

		T.rfirst.push_back(T.rseq.size());
	}
}

static void build(Matrix& m, int rows, const std::vector<uint32_t>& row, const std::vector<uint32_t>& column, const std::vector<double>& u) {
	int64_t U = row.size();

	m.start.assign(rows + 1, 0);

	for (int64_t e = 0; e < U; ++e)
		if (u[e] != 0)
			++m.start[row[e]];

	for (int r = 0; r < rows; ++r)
		m.start[r + 1] += m.start[r];

	std::vector<int64_t> at(m.start.begin(), m.start.end() - 1);

	m.index.resize(m.start[rows]);
	m.value.resize(m.start[rows]);

	for (int64_t e = 0; e < U; ++e)
		if (u[e] != 0) {
			int64_t k = at[row[e] - 1]++;

			m.index[k] = column[e] - 1;
			m.value[k] = u[e];
		}
}

static void load_payoffs(Game& g, const char* p, const char* end) {
	int64_t U = g.U;
	int k = omp_get_max_threads();
	std::vector<const char*> starts(k + 1, end);

	starts[0] = p;

	for (int i = 1; i < k; ++i)
		starts[i] = std::max(starts[i - 1], next_line(p + (end - p) * i / k, end));

	std::vector<int64_t> counts(k, 0);

	#pragma omp parallel for schedule(static, 1)
	for (int i = 0; i < k; ++i)
		for (const char* q = starts[i]; q < starts[i + 1]; q = next_line(q, starts[i + 1])) {
			const char* r = skip(q, starts[i + 1]);

			if (r < starts[i + 1] && *r != '\n')
				++counts[i];
		}

	std::vector<int64_t> first(k + 1, 0);

	for (int i = 0; i < k; ++i)
		first[i + 1] = first[i] + counts[i];

	if (first[k] < U)
		die("%ld payoffs for %ld", (long)first[k], (long)U);

	std::vector<uint32_t> rs[2];
	std::vector<double> us[2];

	for (int t = 0; t < 2; ++t) {
		rs[t].resize(U);
		us[t].resize(U);
	}

	std::vector<int> bad(k, 0);
	uint32_t R[2] = {(uint32_t)g.team[0].R, (uint32_t)g.team[1].R};

	#pragma omp parallel for schedule(static, 1)
	for (int i = 0; i < k; ++i) {
		int64_t l = first[i];
		const char* q = starts[i];
		const char* e = starts[i + 1];

		while (q < e && l < U) {
			const char* r = skip(q, e);

			if (r >= e || *r == '\n') {
				q = next_line(r, e);
				continue;
			}

			for (int j = 0; j < 4; ++j) {
				r = skip(r, e);

				const char* t = token(r, e);

				if (t == r || (j < 2 ? !natural(r, t, rs[j][l]) || rs[j][l] < 1 || rs[j][l] > R[j] : !real(r, t, us[j - 2][l])))
					bad[i] = 1;

				r = t;
			}

			r = skip(r, e);

			if (r < e && *r != '\n')
				bad[i] = 1;

			q = next_line(r, e);
			++l;
		}
	}

	for (int i = 0; i < k; ++i)
		if (bad[i])
			die("bad payoff line");

	build(g.payoff[0], g.team[0].R, rs[0], rs[1], us[0]);
	build(g.payoff[1], g.team[1].R, rs[1], rs[0], us[1]);
}

static Game load(const char* path) {
	Text text(path);
	Game g;
	const char* p = text.begin;
	const char* end = text.end;
	const char* q = next_line(p, end);
	std::string header(p, q);
	char type[8] = {0};
	long n = 0;
	long J[2];
	long S[2];
	long R[2];
	long U = 0;

	if (sscanf(header.c_str(), "p %7s %ld %ld %ld %ld %ld %ld %ld %ld", type, &n, J, S, R, J + 1, S + 1, R + 1, &U) != 9 || strcmp(type, "rfg"))
		die("not 2-team UOFTCPRG RFG");

	if (n != 2)
		die("%ld teams", n);

	for (int t = 0; t < 2; ++t) {
		if (J[t] < 0 || S[t] < 0 || R[t] < 1 || J[t] >= INT32_MAX || S[t] >= INT32_MAX || R[t] >= INT32_MAX)
			die("team %d: bad header", t + 1);

		g.team[t].J = J[t];
		g.team[t].S = S[t];
		g.team[t].R = R[t];
	}

	g.U = U;
	p = q;

	for (int t = 0; t < 2; ++t)
		load_team(g.team[t], t, p, end);

	load_payoffs(g, p, end);

	return g;
}

struct Layout {
	int K = 0;
	int JS = 0;
	int SS = 0;
	std::vector<int> kidfirst;
	std::vector<int> kid;
	std::vector<int> rank;
	std::vector<int> byrank;
	std::vector<char> random;
	std::vector<int> sup;
	std::vector<int> sfirst;
	std::vector<int> level;
	std::vector<int> cfirst;
	std::vector<int> child;
	std::vector<int> ndp;
	std::vector<int> nkfirst;
	std::vector<int> nkdp;
	std::vector<int> ncomps;
	std::vector<int> ss;
	std::vector<int> nfirst;
	std::vector<int> nseq;
	std::vector<int> ifirst;
	std::vector<int> inv;
};

static void group(int n, const std::vector<int>& key, std::vector<int>& first, std::vector<int>& item) {
	first.assign(n + 1, 0);

	for (int k : key)
		if (k >= 0)
			++first[k + 1];

	for (int i = 0; i < n; ++i)
		first[i + 1] += first[i];

	std::vector<int> at(first.begin(), first.end() - 1);

	item.resize(first[n]);

	for (size_t i = 0; i < key.size(); ++i)
		if (key[i] >= 0)
			item[at[key[i]]++] = i;
}

static std::vector<int> schedule(const Team& T, const std::vector<int>& depth) {
	int J = T.J;
	std::vector<std::vector<int>> paths;
	std::unordered_map<uint64_t, int> seen;
	double work = 0;

	auto walk = [&](int r) {
		paths.clear();

		for (int e = T.rfirst[r]; e < T.rfirst[r + 1]; ++e) {
			paths.emplace_back();

			for (int s = T.rseq[e]; s; s = T.up[T.owner[s]])
				paths.back().push_back(s);
		}
	};

	for (int r = 0; r < T.R; ++r) {
		walk(r);

		for (size_t a = 0; a < paths.size(); ++a)
			for (size_t b = a + 1; b < paths.size(); ++b)
				work += (double)paths[a].size() * paths[b].size();
	}

	std::vector<int> byrank(J);
	std::vector<int> indegree(J, 0);
	std::vector<std::vector<int>> next(J);

	for (int j = 0; j < J; ++j) {
		byrank[j] = j;

		if (T.up[j]) {
			next[T.owner[T.up[j]]].push_back(j);
			++indegree[j];
		}
	}

	if (work <= 1 << 26) {
		auto observe = [&](int k, int s) {
			int j = T.owner[s];

			if (T.first[j + 1] - T.first[j] < 2)
				return;

			auto it = seen.emplace((uint64_t)k * J + j, s).first;

			if (it->second != s)
				it->second = 0;
		};

		for (int r = 0; r < T.R; ++r) {
			walk(r);

			for (size_t a = 0; a < paths.size(); ++a)
				for (size_t b = a + 1; b < paths.size(); ++b)
					for (int s : paths[a])
						for (int x : paths[b]) {
							observe(T.owner[x], s);
							observe(T.owner[s], x);
						}
		}

		for (const auto& [key, s] : seen) {
			int k = key / J;
			int j = key % J;

			auto it = seen.find((uint64_t)j * J + k);

			if (s && (it == seen.end() || !it->second)) {
				next[j].push_back(k);
				++indegree[k];
			}
		}
	}

	auto later = [&](int a, int b) {
		return depth[a] > depth[b] || (depth[a] == depth[b] && a > b);
	};
	std::priority_queue<int, std::vector<int>, decltype(later)> ready(later);
	std::vector<char> done(J, 0);
	int n = 0;

	for (int j = 0; j < J; ++j)
		if (!indegree[j])
			ready.push(j);

	while (n < J) {
		if (ready.empty()) {
			int best = -1;

			for (int j = 0; j < J; ++j)
				if (!done[j] && (!T.up[j] || done[T.owner[T.up[j]]]) && (best < 0 || later(best, j)))
					best = j;

			ready.push(best);
		}

		int j = ready.top();

		ready.pop();

		if (done[j])
			continue;

		done[j] = 1;
		byrank[n++] = j;

		for (int k : next[j])
			if (!--indegree[k])
				ready.push(k);
	}

	return byrank;
}

static Layout layout(const Team& T, int t) {
	Layout L;
	int J = T.J;
	int R = T.R;
	std::vector<int> order;
	std::vector<int> depth;
	std::vector<int> comp;
	std::vector<int> size;
	std::vector<int> smap;

	group(T.S + 1, T.up, L.kidfirst, L.kid);
	depth.assign(J, -1);
	comp.assign(J, -1);

	for (int e = L.kidfirst[0]; e < L.kidfirst[1]; ++e) {
		int j = L.kid[e];

		depth[j] = 0;
		comp[j] = L.K++;
		order.push_back(j);
	}

	for (size_t o = 0; o < order.size(); ++o) {
		int j = order[o];

		for (int e = T.first[j]; e < T.first[j + 1]; ++e)
			for (int f = L.kidfirst[T.act[e]]; f < L.kidfirst[T.act[e] + 1]; ++f) {
				int i = L.kid[f];

				depth[i] = depth[j] + 1;
				comp[i] = comp[j];
				order.push_back(i);
			}
	}

	if ((int)order.size() != J)
		die("team %d: unreachable decision points", t + 1);

	L.byrank = schedule(T, depth);
	L.rank.resize(J);

	for (int b = 0; b < J; ++b)
		L.rank[L.byrank[b]] = b;

	int K = L.K;
	std::vector<char> bad(K, 0);
	std::vector<std::vector<int>> adjacent(K);
	std::vector<uint64_t> bits;
	std::unordered_set<uint64_t> edges;
	std::vector<int> cs;

	size.assign(K, 0);

	for (int j = 0; j < J; ++j)
		++size[comp[j]];

	if (K <= 16384)
		bits.assign(((size_t)K * K + 63) / 64, 0);

	auto connect = [&](int a, int b) {
		uint64_t key = (uint64_t)a * K + b;

		if (bits.size()) {
			if (bits[key / 64] >> (key % 64) & 1)
				return;

			bits[key / 64] |= 1ull << (key % 64);
		} else if (!edges.insert(key).second)
			return;

		adjacent[a].push_back(b);
		adjacent[b].push_back(a);
	};

	for (int r = 0; r < R; ++r) {
		cs.clear();

		for (int e = T.rfirst[r]; e < T.rfirst[r + 1]; ++e)
			cs.push_back(comp[T.owner[T.rseq[e]]]);

		std::sort(cs.begin(), cs.end());

		for (size_t i = 0; i < cs.size(); ++i) {
			if (i > 0 && cs[i] == cs[i - 1]) {
				bad[cs[i]] = 1;
				continue;
			}

			for (size_t k = i + 1; k < cs.size(); ++k)
				if (cs[k] != cs[i] && (k == i + 1 || cs[k] != cs[k - 1]))
					connect(cs[i], cs[k]);
		}
	}

	std::vector<char> gone(bad);
	std::vector<int> degree(K, 0);

	L.random.assign(K, 0);

	for (int k = 0; k < K; ++k)
		for (int i : adjacent[k])
			if (!gone[i])
				++degree[k];

	auto remove = [&](int k) {
		gone[k] = 1;

		for (int i : adjacent[k])
			if (!gone[i])
				--degree[i];
	};

	while (true) {
		int best = -1;
		double score = -1;

		for (int k = 0; k < K; ++k)
			if (!gone[k] && (double)size[k] / (degree[k] + 1) > score) {
				score = (double)size[k] / (degree[k] + 1);
				best = k;
			}

		if (best < 0)
			break;

		L.random[best] = 1;
		remove(best);

		for (int i : adjacent[best])
			if (!gone[i])
				remove(i);
	}

	smap.assign(T.S + 1, -1);
	smap[0] = 0;
	L.sfirst = {1};

	for (int j : order) {
		if (!L.random[comp[j]]) {
			L.ndp.push_back(j);
			continue;
		}

		int sj = L.JS++;

		L.sup.push_back(smap[T.up[j]]);

		if (L.sup.back() < 0)
			die("team %d: bad randomized decision point", t + 1);

		for (int e = T.first[j]; e < T.first[j + 1]; ++e)
			smap[T.act[e]] = ++L.SS;

		L.sfirst.push_back(L.SS + 1);

		while ((int)L.level.size() <= depth[j])
			L.level.push_back(sj);
	}

	L.level.push_back(L.JS);
	group(L.SS + 1, L.sup, L.cfirst, L.child);

	std::vector<int> key(L.ndp.size());

	for (size_t i = 0; i < L.ndp.size(); ++i)
		key[i] = comp[L.ndp[i]];

	group(K, key, L.nkfirst, L.nkdp);

	for (int& i : L.nkdp)
		i = L.ndp[i];

	for (int k = 0; k < K; ++k)
		if (!L.random[k])
			L.ncomps.push_back(k);

	L.ss.assign(R, 0);
	L.nfirst = {0};

	for (int r = 0; r < R; ++r) {
		for (int e = T.rfirst[r]; e < T.rfirst[r + 1]; ++e) {
			int s = T.rseq[e];

			if (smap[s] > 0) {
				if (L.ss[r])
					die("team %d: realization %d has 2 randomized sequences", t + 1, r + 1);

				L.ss[r] = smap[s];
			} else
				L.nseq.push_back(s);
		}

		L.nfirst.push_back(L.nseq.size());
	}

	L.ifirst.assign(T.S + 2, 0);

	for (int s : L.nseq)
		++L.ifirst[s + 1];

	for (int s = 0; s <= T.S; ++s)
		L.ifirst[s + 1] += L.ifirst[s];

	std::vector<int> at(L.ifirst.begin(), L.ifirst.end() - 1);

	L.inv.resize(L.nseq.size());

	for (int r = 0; r < R; ++r)
		for (int e = L.nfirst[r]; e < L.nfirst[r + 1]; ++e)
			L.inv[at[L.nseq[e]]++] = r;

	return L;
}

struct Column {
	std::vector<int> pick;
	std::vector<int> lfirst;
	std::vector<int> lreal;
};

static void select(const Team& T, const Layout& L, const std::vector<int>& pick, std::vector<char>& sel) {
	sel.assign(T.S + 1, 0);
	sel[0] = 1;

	for (int j : L.ndp)
		if (sel[T.up[j]])
			sel[pick[j]] = 1;
}

static bool alive(const Layout& L, const std::vector<char>& sel, int r) {
	for (int e = L.nfirst[r]; e < L.nfirst[r + 1]; ++e)
		if (!sel[L.nseq[e]])
			return false;

	return true;
}

static Column column(const Team& T, const Layout& L, const std::vector<int>& pick) {
	Column c;
	std::vector<char> sel;
	std::vector<int> key(T.R, -1);

	c.pick = pick;
	select(T, L, pick, sel);

	for (int r = 0; r < T.R; ++r)
		if (alive(L, sel, r))
			key[r] = L.ss[r];

	group(L.SS + 1, key, c.lfirst, c.lreal);

	return c;
}

struct Player {
	const Team* T = nullptr;
	const Layout* L = nullptr;
	int B = 0;
	std::vector<Column> columns;
	std::vector<double> x;
	std::vector<double> average;
	std::vector<double> g;
	std::vector<double> b;
	std::vector<double> regret;
	std::vector<double> M;
	std::vector<double> Q;
	std::vector<double> V;
	std::vector<double> W;
	std::vector<double> rho;
	std::vector<double> h;
};

static void update(Player& P, int c, int sj, bool best) {
	const Layout& L = *P.L;
	size_t base = (size_t)c * P.B;
	size_t vbase = (size_t)c * L.JS;
	int a0 = L.sfirst[sj];
	int a1 = L.sfirst[sj + 1];
	double v = best ? -INFINITY : 0;
	double vm = 0;
	double sum = 0;

	for (int a = a0; a < a1; ++a) {
		double u = P.g[base + a];
		double m = u;

		for (int e = L.cfirst[a]; e < L.cfirst[a + 1]; ++e) {
			u += P.V[vbase + L.child[e]];

			if (!best)
				m += P.W[vbase + L.child[e]];
		}

		P.Q[base + a] = u;

		if (best)
			v = std::max(v, u);
		else {
			v += P.b[base + a] * u;
			P.M[base + a] = m;
			vm += P.b[base + a] * m;
		}
	}

	P.V[vbase + sj] = v;

	if (best)
		return;

	for (int a = a0; a < a1; ++a) {
		double u = P.Q[base + a];
		double m = P.M[base + a];
		double r = u - v;
		double d = m - vm;

		if (fabs(r) <= 0x1p-45 * fabs(u))
			r = 0;

		if (fabs(d) <= 0x1p-45 * fabs(m))
			d = 0;

		double z = std::max(P.regret[base + a] + r, 0.0);

		P.regret[base + a] = z;
		z = std::max(z + d, 0.0);
		sum += z;
		P.Q[base + a] = z;
	}

	vm = 0;

	for (int a = a0; a < a1; ++a) {
		P.b[base + a] = sum > 0 ? P.Q[base + a] / sum : 1.0 / (a1 - a0);
		vm += P.b[base + a] * P.M[base + a];
	}

	P.W[vbase + sj] = vm;
}

static double root(Player& P, bool best) {
	const Layout& L = *P.L;
	int C = P.columns.size();
	double v = best ? -INFINITY : 0;
	double vm = 0;
	double sum = 0;

	for (int c = 0; c < C; ++c) {
		size_t base = (size_t)c * P.B;
		size_t vbase = (size_t)c * L.JS;
		double u = P.g[base];
		double m = u;

		for (int e = L.cfirst[0]; e < L.cfirst[1]; ++e) {
			u += P.V[vbase + L.child[e]];

			if (!best)
				m += P.W[vbase + L.child[e]];
		}

		P.Q[base] = u;

		if (best)
			v = std::max(v, u);
		else {
			v += P.b[base] * u;
			P.M[base] = m;
			vm += P.b[base] * m;
		}
	}

	if (best)
		return v;

	for (int c = 0; c < C; ++c) {
		size_t base = (size_t)c * P.B;
		double u = P.Q[base];
		double m = P.M[base];
		double r = u - v;
		double d = m - vm;

		if (fabs(r) <= 0x1p-45 * fabs(u))
			r = 0;

		if (fabs(d) <= 0x1p-45 * fabs(m))
			d = 0;

		double z = std::max(P.regret[base] + r, 0.0);

		P.regret[base] = z;
		z = std::max(z + d, 0.0);
		sum += z;
		P.Q[base] = z;
	}

	for (int c = 0; c < C; ++c) {
		size_t base = (size_t)c * P.B;

		P.b[base] = sum > 0 ? P.Q[base] / sum : 1.0 / C;
	}

	return v;
}

static double updates(Player& P, bool best) {
	const Layout& L = *P.L;
	int64_t C = P.columns.size();

	for (int d = (int)L.level.size() - 2; d >= 0; --d) {
		int j0 = L.level[d];
		int64_t n = L.level[d + 1] - j0;
		int64_t total = C * n;

		#pragma omp parallel for schedule(static) if (total > 1024)
		for (int64_t i = 0; i < total; ++i)
			update(P, i / n, j0 + i % n, best);
	}

	return root(P, best);
}

static void strategy(Player& P) {
	const Layout& L = *P.L;
	int64_t C = P.columns.size();

	for (int64_t c = 0; c < C; ++c)
		P.x[c * P.B] = P.b[c * P.B];

	for (int d = 0; d + 1 < (int)L.level.size(); ++d) {
		int j0 = L.level[d];
		int64_t n = L.level[d + 1] - j0;
		int64_t total = C * n;

		#pragma omp parallel for schedule(static) if (total > 1024)
		for (int64_t i = 0; i < total; ++i) {
			int sj = j0 + i % n;
			size_t base = (size_t)(i / n) * P.B;
			double x = P.x[base + L.sup[sj]];

			for (int a = L.sfirst[sj]; a < L.sfirst[sj + 1]; ++a)
				P.x[base + a] = x * P.b[base + a];
		}
	}
}

static void add(Player& P, const std::vector<int>& pick) {
	const Layout& L = *P.L;
	size_t C = P.columns.size();
	size_t n = (C + 1) * P.B;

	P.columns.push_back(column(*P.T, L, pick));

	for (std::vector<double>* v : {&P.x, &P.average, &P.g, &P.regret, &P.M, &P.Q, &P.b})
		v->resize(n, 0);

	P.V.resize((C + 1) * L.JS, 0);
	P.W.resize((C + 1) * L.JS, 0);

	for (int sj = 0; sj < L.JS; ++sj)
		for (int a = L.sfirst[sj]; a < L.sfirst[sj + 1]; ++a)
			P.b[C * P.B + a] = 1.0 / (L.sfirst[sj + 1] - L.sfirst[sj]);

	P.b[C * P.B] = C ? 0 : 1;
	strategy(P);
}

static void reach(const Player& P, const std::vector<double>& x, std::vector<double>& rho) {
	int n = P.L->SS + 1;

	rho.assign(P.T->R, 0);

	for (size_t c = 0; c < P.columns.size(); ++c) {
		const Column& K = P.columns[c];
		const double* y = &x[c * P.B];

		#pragma omp parallel for schedule(static) if (K.lreal.size() > 65536)
		for (int s = 0; s < n; ++s)
			for (int e = K.lfirst[s]; e < K.lfirst[s + 1]; ++e)
				rho[K.lreal[e]] += y[s];
	}
}

static void product(const Matrix& m, const std::vector<double>& in, std::vector<double>& out) {
	int64_t rows = m.start.size() - 1;

	out.resize(rows);

	#pragma omp parallel for schedule(dynamic, 1024)
	for (int64_t r = 0; r < rows; ++r) {
		double sum = 0;

		for (int64_t e = m.start[r]; e < m.start[r + 1]; ++e)
			sum += m.value[e] * in[m.index[e]];

		out[r] = sum;
	}
}

static void gradient(Player& P) {
	int n = P.L->SS + 1;

	for (size_t c = 0; c < P.columns.size(); ++c) {
		const Column& K = P.columns[c];
		double* g = &P.g[c * P.B];

		#pragma omp parallel for schedule(static) if (K.lreal.size() > 65536)
		for (int s = 0; s < n; ++s) {
			double sum = 0;

			for (int e = K.lfirst[s]; e < K.lfirst[s + 1]; ++e)
				sum += P.h[K.lreal[e]];

			g[s] = sum;
		}
	}
}

struct Clock {
	double t = 0;
	double total = 0;
	double fraction = 1;
};

static void iterate(Player* P, const Game& G, Clock& clock) {
	clock.t += 1;
	clock.total += clock.t * clock.t;
	clock.fraction = clock.t * clock.t / clock.total;

	for (int p = 0; p < 2; ++p) {
		Player& A = P[p];
		size_t n = A.x.size();

		reach(P[!p], P[!p].x, P[!p].rho);
		product(G.payoff[p], P[!p].rho, A.h);
		gradient(A);

		#pragma omp parallel for schedule(static) if (n > 65536)
		for (size_t i = 0; i < n; ++i)
			A.average[i] += clock.fraction * (A.x[i] - A.average[i]);

		updates(A, false);
		strategy(A);
	}
}

struct Evaluation {
	double value[2] = {0, 0};
	double response[2] = {0, 0};
	double gap = INFINITY;
};

static Evaluation evaluate(Player* P, const Game& G) {
	Evaluation E;
	std::vector<double> own;

	for (int p = 0; p < 2; ++p) {
		reach(P[!p], P[!p].average, P[!p].rho);
		product(G.payoff[p], P[!p].rho, P[p].h);
		gradient(P[p]);
		E.response[p] = updates(P[p], true);
		reach(P[p], P[p].average, own);

		double v = 0;

		for (size_t r = 0; r < own.size(); ++r)
			v += own[r] * P[p].h[r];

		E.value[p] = v;
	}

	E.gap = (E.response[0] - E.value[0] + E.response[1] - E.value[1]) / 2;

	return E;
}

struct Local {
	std::vector<char> sel;
	std::vector<char> ssel;
	std::vector<double> W;
	std::vector<double> val;
	std::vector<int> spick;
	std::vector<double> w;
	std::vector<double> nval;
};

static double value(const Team& T, const Layout& L, const std::vector<double>& h, const std::vector<int>& pick, Local& Z) {
	select(T, L, pick, Z.sel);
	Z.W.assign(L.SS + 1, 0);
	Z.val.resize(L.JS);
	Z.spick.resize(L.JS);

	for (int r = 0; r < T.R; ++r)
		if (alive(L, Z.sel, r))
			Z.W[L.ss[r]] += h[r];

	for (int sj = L.JS - 1; sj >= 0; --sj) {
		double best = -INFINITY;

		for (int a = L.sfirst[sj]; a < L.sfirst[sj + 1]; ++a) {
			double v = Z.W[a];

			for (int e = L.cfirst[a]; e < L.cfirst[a + 1]; ++e)
				v += Z.val[L.child[e]];

			if (v > best) {
				best = v;
				Z.spick[sj] = a;
			}
		}

		Z.val[sj] = best;
	}

	double total = Z.W[0];

	for (int e = L.cfirst[0]; e < L.cfirst[1]; ++e)
		total += Z.val[L.child[e]];

	Z.ssel.assign(L.SS + 1, 0);
	Z.ssel[0] = 1;

	for (int sj = 0; sj < L.JS; ++sj)
		if (Z.ssel[L.sup[sj]])
			Z.ssel[Z.spick[sj]] = 1;

	return total;
}

static void sweep(const Team& T, const Layout& L, const std::vector<double>& h, std::vector<int>& pick, Local& Z) {
	Z.w.resize(T.S + 1);
	Z.nval.resize(T.J);

	for (int k : L.ncomps) {
		for (int e = L.nkfirst[k]; e < L.nkfirst[k + 1]; ++e) {
			int j = L.nkdp[e];

			for (int f = T.first[j]; f < T.first[j + 1]; ++f) {
				int a = T.act[f];
				double sum = 0;

				for (int i = L.ifirst[a]; i < L.ifirst[a + 1]; ++i) {
					int r = L.inv[i];
					bool ok = Z.ssel[L.ss[r]];

					for (int q = L.nfirst[r]; ok && q < L.nfirst[r + 1]; ++q)
						ok = L.nseq[q] == a || Z.sel[L.nseq[q]];

					if (ok)
						sum += h[r];
				}

				Z.w[a] = sum;
			}
		}

		for (int e = L.nkfirst[k + 1] - 1; e >= L.nkfirst[k]; --e) {
			int j = L.nkdp[e];
			double best = -INFINITY;

			for (int f = T.first[j]; f < T.first[j + 1]; ++f) {
				int a = T.act[f];
				double v = Z.w[a];

				for (int i = L.kidfirst[a]; i < L.kidfirst[a + 1]; ++i)
					v += Z.nval[L.kid[i]];

				if (v > best) {
					best = v;
					pick[j] = a;
				}
			}

			Z.nval[j] = best;
		}

		for (int e = L.nkfirst[k]; e < L.nkfirst[k + 1]; ++e) {
			int j = L.nkdp[e];

			for (int f = T.first[j]; f < T.first[j + 1]; ++f)
				Z.sel[T.act[f]] = 0;

			if (Z.sel[T.up[j]])
				Z.sel[pick[j]] = 1;
		}
	}
}

static double climb(const Team& T, const Layout& L, const std::vector<double>& h, std::vector<int>& pick, Local& Z, double tol) {
	double v = value(T, L, h, pick, Z);

	for (int i = 0; i < 1000; ++i) {
		sweep(T, L, h, pick, Z);

		double w = value(T, L, h, pick, Z);
		bool better = w > v + tol;

		v = w;

		if (!better)
			break;
	}

	return v;
}

struct Response {
	double value = -INFINITY;
	double bound = INFINITY;
	bool exact = false;
	std::vector<int> pick;
};

static uint64_t mix(uint64_t x) {
	x += 0x9e3779b97f4a7c15;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9;
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb;

	return x ^ (x >> 31);
}

struct Graph {
	long nodes = 0;
	long loose = 0;
	std::vector<int> first = {0};
	std::vector<int> point;
	std::vector<int> seq;
	std::vector<int64_t> start = {0};
	std::vector<int> item;
	std::vector<int> top;
};

struct Build {
	struct Entry {
		uint64_t a;
		uint64_t b;
		int node;
	};

	struct Part {
		size_t from;
		size_t to;
		int b;
		uint64_t a;
		uint64_t c;
	};

	struct Edge {
		int s;
		size_t at;
	};

	const Team& T;
	const Layout& L;
	Graph& D;
	long budget;
	std::vector<Entry> table;
	size_t used = 0;
	std::vector<int> pfirst = {0};
	std::vector<int> prank;
	std::vector<int> pseq;
	std::vector<int> list;
	std::vector<int> act;
	std::vector<int> stamp;
	std::vector<int> rep;
	std::vector<int> uf;
	std::vector<int> low;
	std::vector<int> id;
	std::vector<Part> parts;
	std::vector<int> pending;
	std::vector<Edge> edges;
	int clock = 0;

	Build(const Team& T, const Layout& L, Graph& D, long budget) : T(T), L(L), D(D), budget(budget) {
		std::vector<std::pair<int, int>> path;

		table.resize(1 << 16);
		list.resize(T.R);

		for (int r = 0; r < T.R; ++r) {
			list[r] = r;
			path.clear();

			for (int e = T.rfirst[r]; e < T.rfirst[r + 1]; ++e)
				for (int s = T.rseq[e]; s; s = T.up[T.owner[s]])
					path.push_back({L.rank[T.owner[s]], s});

			std::sort(path.begin(), path.end());

			for (auto [k, s] : path) {
				prank.push_back(k);
				pseq.push_back(s);
			}

			pfirst.push_back(prank.size());
		}

		stamp.assign(T.J, 0);
		rep.resize(T.J);
	}

	Entry& find(uint64_t a, uint64_t b) {
		size_t m = table.size() - 1;

		for (size_t i = a & m;; i = (i + 1) & m)
			if (!table[i].node || (table[i].a == a && table[i].b == b))
				return table[i];
	}

	void store(uint64_t a, uint64_t b, int node) {
		find(a, b) = {a, b, node + 1};

		if (++used * 2 <= table.size())
			return;

		std::vector<Entry> old(table.size() * 2);

		old.swap(table);

		for (const Entry& e : old)
			if (e.node)
				find(e.a, e.b) = e;
	}

	int root(int i) {
		while (uf[i] != i)
			i = uf[i] = uf[uf[i]];

		return i;
	}

	int through(int r, int b) {
		auto end = prank.begin() + pfirst[r + 1];
		auto it = std::lower_bound(prank.begin() + pfirst[r], end, b);

		return it != end && *it == b ? pseq[it - prank.begin()] : 0;
	}

	int finish(int j, size_t mark, size_t emark) {
		int node = D.point.size();

		D.point.push_back(j);

		for (size_t k = emark; k < edges.size(); ++k) {
			size_t end = k + 1 < edges.size() ? edges[k + 1].at : pending.size();

			D.seq.push_back(edges[k].s);
			D.item.insert(D.item.end(), pending.begin() + edges[k].at, pending.begin() + end);
			D.start.push_back(D.item.size());
		}

		D.first.push_back(D.seq.size());
		pending.resize(mark);
		edges.resize(emark);

		return node;
	}

	void split(size_t from, size_t to, int tau) {
		size_t n = to - from;

		++clock;
		uf.resize(n);
		low.resize(n);

		for (size_t i = 0; i < n; ++i) {
			int r = list[from + i];

			uf[i] = i;
			low[i] = INT_MAX;

			for (int e = pfirst[r + 1] - 1; e >= pfirst[r] && prank[e] > tau; --e) {
				int k = prank[e];

				low[i] = k;

				if (stamp[k] != clock) {
					stamp[k] = clock;
					rep[k] = i;
				} else {
					int x = root(i);
					int y = root(rep[k]);

					if (x != y)
						uf[std::max(x, y)] = std::min(x, y);
				}
			}

			if (low[i] == INT_MAX)
				pending.push_back(-1 - r);
		}

		size_t base = parts.size();

		id.assign(n, -1);

		for (size_t i = 0; i < n; ++i) {
			if (low[i] == INT_MAX)
				continue;

			int q = root(i);
			int r = list[from + i];

			if (id[q] < 0) {
				id[q] = parts.size() - base;
				parts.push_back({0, 0, INT_MAX, 0, 0});
			}

			Part& p = parts[base + id[q]];

			++p.to;
			p.b = std::min(p.b, low[i]);
			p.a += mix(2 * (uint64_t)r);
			p.c += mix(2 * (uint64_t)r + 1);
		}

		size_t at = list.size();
		size_t end = parts.size();

		for (size_t c = base; c < end; ++c) {
			parts[c].from = at;
			at += parts[c].to;
			parts[c].to = parts[c].from;
		}

		list.resize(at);

		for (size_t i = 0; i < n; ++i)
			if (low[i] != INT_MAX)
				list[parts[base + id[root(i)]].to++] = list[from + i];

		for (size_t c = base; c < end; ++c) {
			Part p = parts[c];
			uint64_t a = p.a ^ mix(p.b);
			uint64_t b = p.c + (uint64_t)p.b * 0x9e3779b97f4a7c15;
			const Entry& e = find(a, b);

			if (e.node)
				pending.push_back(e.node - 1);
			else if (budget >= 0 && D.nodes >= budget) {
				size_t mark = pending.size();
				size_t emark = edges.size();

				edges.push_back({0, mark});

				for (size_t i = p.from; i < p.to; ++i)
					pending.push_back(-1 - list[i]);

				++D.loose;
				pending.push_back(finish(-1, mark, emark));
			} else
				pending.push_back(solve(p.from, p.to, p.b, a, b));
		}

		parts.resize(base);
		list.resize(to);
	}

	int solve(size_t from, size_t to, int b, uint64_t ka, uint64_t kb) {
		int j = L.byrank[b];
		size_t mark = pending.size();
		size_t emark = edges.size();

		++D.nodes;
		act.resize(to);

		for (size_t i = from; i < to; ++i)
			act[i] = through(list[i], b);

		for (int e = T.first[j]; e < T.first[j + 1]; ++e) {
			int s = T.act[e];
			size_t mid = list.size();

			edges.push_back({s, pending.size()});

			for (size_t i = from; i < to; ++i)
				if (!act[i] || act[i] == s)
					list.push_back(list[i]);

			split(mid, list.size(), b);
			list.resize(mid);
		}

		int node = finish(j, mark, emark);

		store(ka, kb, node);

		return node;
	}
};

static void build(const Team& T, const Layout& L, Graph& D, long budget) {
	Build B(T, L, D, budget);

	B.split(0, T.R, -1);
	D.top = B.pending;
}

static double evaluate(const Graph& D, const std::vector<double>& h, std::vector<double>& val, std::vector<int>& choice) {
	int n = D.point.size();

	val.resize(n);
	choice.resize(n);

	for (int i = 0; i < n; ++i) {
		double best = -INFINITY;

		for (int e = D.first[i]; e < D.first[i + 1]; ++e) {
			double v = 0;

			for (int64_t k = D.start[e]; k < D.start[e + 1]; ++k) {
				int x = D.item[k];

				v += x >= 0 ? val[x] : D.seq[e] ? h[-1 - x] : std::max(h[-1 - x], 0.0);
			}

			if (v > best) {
				best = v;
				choice[i] = e;
			}
		}

		val[i] = best;
	}

	double total = 0;

	for (int x : D.top)
		total += x >= 0 ? val[x] : h[-1 - x];

	return total;
}

static void trace(const Graph& D, const std::vector<int>& choice, std::vector<int>& pick) {
	std::vector<int> stack;

	for (int x : D.top)
		if (x >= 0)
			stack.push_back(x);

	while (!stack.empty()) {
		int i = stack.back();
		int e = choice[i];

		stack.pop_back();

		if (D.point[i] < 0)
			continue;

		pick[D.point[i]] = D.seq[e];

		for (int64_t k = D.start[e]; k < D.start[e + 1]; ++k)
			if (D.item[k] >= 0)
				stack.push_back(D.item[k]);
	}
}

static Response respond(const Player& P, const Graph& D, int restarts, std::mt19937_64& rng, double tol) {
	const Team& T = *P.T;
	const Layout& L = *P.L;
	Response out;
	std::vector<double> val;
	std::vector<int> choice;
	std::vector<int> pick = P.columns[0].pick;

	out.bound = evaluate(D, P.h, val, choice);
	trace(D, choice, pick);

	if (!D.loose) {
		out.value = out.bound;
		out.exact = true;
		out.pick = pick;

		return out;
	}

	Local Z;
	std::vector<std::vector<int>> starts = {pick};

	for (const Column& c : P.columns)
		starts.push_back(c.pick);

	for (int i = 0; i < restarts; ++i) {
		for (int j : L.ndp)
			pick[j] = T.act[T.first[j] + rng() % (T.first[j + 1] - T.first[j])];

		starts.push_back(pick);
	}

	for (std::vector<int>& start : starts) {
		double v = climb(T, L, P.h, start, Z, tol);

		if (v > out.value) {
			out.value = v;
			out.pick = start;
		}
	}

	return out;
}

struct Flow {
	const Graph* D = nullptr;
	int R = 0;
	std::vector<double> b;
	std::vector<double> regret;
	std::vector<double> Q;
	std::vector<double> M;
	std::vector<double> V;
	std::vector<double> W;
	std::vector<double> x;
	std::vector<double> rho;
	std::vector<double> average;
	std::vector<double> h;
};

static void start(Flow& F, const Graph& D, int R) {
	int n = D.point.size();

	F.D = &D;
	F.R = R;
	F.b.resize(D.seq.size());
	F.regret.assign(D.seq.size(), 0);
	F.Q.resize(D.seq.size());
	F.M.resize(D.seq.size());
	F.V.resize(n);
	F.W.resize(n);
	F.x.resize(n);
	F.average.assign(R, 0);

	for (int i = 0; i < n; ++i)
		for (int e = D.first[i]; e < D.first[i + 1]; ++e)
			F.b[e] = 1.0 / (D.first[i + 1] - D.first[i]);
}

static void reach(Flow& F, std::vector<double>& rho) {
	const Graph& D = *F.D;
	int n = D.point.size();

	rho.assign(F.R, 0);
	std::fill(F.x.begin(), F.x.end(), 0);

	for (int k : D.top)
		(k >= 0 ? F.x[k] : rho[-1 - k]) += 1;

	for (int i = n - 1; i >= 0; --i) {
		double x = F.x[i];

		if (x == 0)
			continue;

		for (int e = D.first[i]; e < D.first[i + 1]; ++e) {
			double f = x * F.b[e];

			if (f == 0)
				continue;

			for (int64_t k = D.start[e]; k < D.start[e + 1]; ++k) {
				int y = D.item[k];

				(y >= 0 ? F.x[y] : rho[-1 - y]) += f;
			}
		}
	}
}

static void sweep(Flow& F) {
	const Graph& D = *F.D;
	int n = D.point.size();

	for (int i = 0; i < n; ++i) {
		int e0 = D.first[i];
		int e1 = D.first[i + 1];
		double v = 0;
		double vm = 0;
		double sum = 0;

		for (int e = e0; e < e1; ++e) {
			double u = 0;
			double m = 0;

			for (int64_t k = D.start[e]; k < D.start[e + 1]; ++k) {
				int y = D.item[k];

				if (y >= 0) {
					u += F.V[y];
					m += F.W[y];
				} else {
					u += F.h[-1 - y];
					m += F.h[-1 - y];
				}
			}

			F.Q[e] = u;
			F.M[e] = m;
			v += F.b[e] * u;
			vm += F.b[e] * m;
		}

		F.V[i] = v;

		for (int e = e0; e < e1; ++e) {
			double u = F.Q[e];
			double m = F.M[e];
			double r = u - v;
			double d = m - vm;

			if (fabs(r) <= 0x1p-45 * fabs(u))
				r = 0;

			if (fabs(d) <= 0x1p-45 * fabs(m))
				d = 0;

			double z = std::max(F.regret[e] + r, 0.0);

			F.regret[e] = z;
			z = std::max(z + d, 0.0);
			sum += z;
			F.Q[e] = z;
		}

		vm = 0;

		for (int e = e0; e < e1; ++e) {
			F.b[e] = sum > 0 ? F.Q[e] / sum : 1.0 / (e1 - e0);
			vm += F.b[e] * F.M[e];
		}

		F.W[i] = vm;
	}
}

static void iterate(Flow* F, const Game& G, Clock& clock) {
	clock.t += 1;
	clock.total += clock.t * clock.t;
	clock.fraction = clock.t * clock.t / clock.total;

	for (int p = 0; p < 2; ++p) {
		Flow& A = F[p];

		reach(F[!p], F[!p].rho);
		product(G.payoff[p], F[!p].rho, A.h);

		for (int r = 0; r < A.R; ++r)
			A.average[r] += clock.fraction * (A.rho[r] - A.average[r]);

		sweep(A);
	}
}

static Evaluation evaluate(Flow* F, const Game& G) {
	Evaluation E;
	std::vector<double> val;
	std::vector<int> choice;

	for (int p = 0; p < 2; ++p) {
		product(G.payoff[p], F[!p].average, F[p].h);
		E.response[p] = evaluate(*F[p].D, F[p].h, val, choice);

		double v = 0;

		for (int r = 0; r < F[p].R; ++r)
			v += F[p].average[r] * F[p].h[r];

		E.value[p] = v;
	}

	E.gap = (E.response[0] - E.value[0] + E.response[1] - E.value[1]) / 2;

	return E;
}

struct Columns {
	Player* P = nullptr;
	Clock clock;
	long t = 0;
	double tolerance = INFINITY;
	double low = INFINITY;
	double high = INFINITY;
	bool exact[2] = {true, true};
	Evaluation E;
	double time = 0;
};

struct Flows {
	Flow F[2];
	Clock clock;
	long t = 0;
	Evaluation E;
	double time = 0;
};

static bool step(Columns& S, const Game& G, const Layout* L, const Graph* D, long T, long check, double epsilon, int restarts, std::mt19937_64& rng) {
	Player* P = S.P;
	double t0 = now();

	for (long i = 0; i < check && S.t < T; ++i, ++S.t)
		iterate(P, G, S.clock);

	S.E = evaluate(P, G);

	if (S.E.gap > S.tolerance && S.t < T)
		return false;

	Response A[2];
	double tol[2];

	for (int p = 0; p < 2; ++p) {
		double scale = 0;

		for (double x : P[p].h)
			scale += fabs(x);

		tol[p] = 1e-12 * std::max(scale, 1e-300);

		if (L[p].ndp.empty()) {
			A[p].value = A[p].bound = S.E.response[p];
			A[p].exact = true;
		} else
			A[p] = respond(P[p], D[p], restarts, rng, tol[p]);

		A[p].value = std::max(A[p].value, S.E.response[p]);
		A[p].bound = std::max(A[p].bound, A[p].value);
		S.exact[p] = A[p].exact;
	}

	S.low = (A[0].value - S.E.value[0] + A[1].value - S.E.value[1]) / 2;
	S.high = (A[0].bound - S.E.value[0] + A[1].bound - S.E.value[1]) / 2;

	say(
		"columns: %ld iterations, %zu+%zu columns, restricted %.6g, exploitability %.6g%s, %.3f s",
		S.t,
		P[0].columns.size(),
		P[1].columns.size(),
		S.E.gap,
		S.low,
		S.exact[0] && S.exact[1] ? "" : (" to " + std::to_string(S.high)).c_str(),
		S.time + now() - t0
	);

	if (S.high <= epsilon || S.t >= T)
		return true;

	int added = 0;

	for (int p = 0; p < 2; ++p)
		if (!L[p].ndp.empty() && A[p].value > S.E.response[p] + std::max(epsilon / 8, 1e3 * tol[p])) {
			add(P[p], A[p].pick);
			++added;
		}

	if (added) {
		S.clock = {};
		S.tolerance = std::max(epsilon / 4, S.low / 8);
	} else {
		if (S.E.gap <= epsilon / 4)
			return true;

		S.tolerance = std::max(epsilon / 4, std::min(S.tolerance, S.E.gap) / 4);
	}

	return false;
}

static bool step(Flows& S, const Game& G, long T, long check, double epsilon) {
	double t0 = now();

	for (long i = 0; i < check && S.t < T; ++i, ++S.t)
		iterate(S.F, G, S.clock);

	S.E = evaluate(S.F, G);
	say("flows: %ld iterations, exploitability %.6g, %.3f s", S.t, S.E.gap, S.time + now() - t0);

	return S.E.gap <= epsilon || S.t >= T;
}

static void print(std::string& out, char tag, const std::vector<double>& v) {
	char b[32];

	out += tag;

	for (double x : v) {
		out += ' ';
		out.append(b, std::to_chars(b, b + sizeof b, x).ptr);
	}

	out += '\n';
}

static const char help[] =
	"usage: firecrew [options] rfg\n"
	"  -t, --iterations N  iterations (default 100000)\n"
	"  -e, --epsilon E     stop once the exploitability is at most E\n"
	"                      (default 1e-6)\n"
	"  -c, --check N       exploitability every N iterations\n"
	"                      (default 100)\n"
	"  -b, --budget N      nodes per team (default 50000000; -1: no\n"
	"                      limit)\n"
	"  -r, --restarts N    random restarts per inexact team best\n"
	"                      response (default 8)\n";

[[noreturn]] static void usage() {
	fputs(help, stderr);
	exit(2);
}

int main(int argc, char** argv) {
	static const option options[] = {
		{"iterations", 1, 0, 't'},
		{"epsilon", 1, 0, 'e'},
		{"check", 1, 0, 'c'},
		{"budget", 1, 0, 'b'},
		{"restarts", 1, 0, 'r'},
		{"help", 0, 0, 'h'},
		{0, 0, 0, 0},
	};
	long T = 100000;
	double epsilon = 1e-6;
	long check = 100;
	long budget = 50000000;
	int restarts = 8;
	int o;

	while ((o = getopt_long(argc, argv, "t:e:c:b:r:h", options, 0)) != -1) {
		switch (o) {
		case 't':
			T = atol(optarg);
			break;
		case 'e':
			epsilon = atof(optarg);
			break;
		case 'c':
			check = atol(optarg);
			break;
		case 'b':
			budget = atol(optarg);
			break;
		case 'r':
			restarts = atoi(optarg);
			break;
		default:
			usage();
		}
	}

	if (argc - optind != 1 || T < 1 || check < 1 || restarts < 0)
		usage();

	double t0 = now();
	Game G = load(argv[optind]);
	Layout L[2] = {layout(G.team[0], 0), layout(G.team[1], 1)};
	Player P[2];
	std::mt19937_64 rng(0);

	say("%ld payoffs, loaded in %.3f s", (long)G.U, now() - t0);

	int64_t size = G.payoff[0].index.size() + G.payoff[1].index.size();

	for (int p = 0; p < 2; ++p) {
		const Team& A = G.team[p];
		int randomized = 0;

		for (int k = 0; k < L[p].K; ++k)
			randomized += L[p].random[k];

		say(
			"team %d: %d decision points, %d sequences, %d realizations, %d of %d components randomized (%d decision points)",
			p + 1,
			A.J,
			A.S,
			A.R,
			randomized,
			L[p].K,
			L[p].JS
		);
		size += A.S + A.R;
		P[p].T = &A;
		P[p].L = &L[p];
		P[p].B = L[p].SS + 1;

		std::vector<int> pick(A.J, 0);

		for (int j = 0; j < A.J; ++j)
			pick[j] = A.act[A.first[j]];

		add(P[p], pick);
	}

	omp_set_num_threads(std::min<int64_t>(omp_get_max_threads(), 1 + size / 65536));

	Graph D[2];

	for (int p = 0; p < 2; ++p) {
		double t = now();

		build(G.team[p], L[p], D[p], budget);
		say(
			"team %d: %ld nodes, %ld loose, %zu edges, %zu items, built in %.3f s",
			p + 1,
			D[p].nodes,
			D[p].loose,
			D[p].seq.size(),
			D[p].item.size(),
			now() - t
		);
	}

	Columns C;
	Flows F;
	bool done[2] = {false, D[0].loose || D[1].loose};

	C.P = P;

	if (!done[1]) {
		for (int p = 0; p < 2; ++p)
			start(F.F[p], D[p], G.team[p].R);

		reach(F.F[0], F.F[0].rho);
	}

	while (!done[0] || !done[1]) {
		double t = now();

		if (done[0] || (!done[1] && F.time < C.time)) {
			done[1] = step(F, G, T, check, epsilon);
			F.time += now() - t;
		} else {
			done[0] = step(C, G, L, D, T, check, epsilon, restarts, rng);
			C.time += now() - t;
		}

		if ((done[0] && C.high <= epsilon) || (done[1] && F.E.gap <= epsilon))
			break;
	}

	std::string out;

	if (F.E.gap < C.high) {
		say("flows: %ld iterations in %.3f s, exploitability %.6g", F.t, F.time, F.E.gap);
		print(out, 'v', {F.E.value[0], F.E.value[1]});
		print(out, 'e', {F.E.gap});
		print(out, 's', F.F[0].average);
		print(out, 's', F.F[1].average);
	} else {
		std::vector<double> rho[2];

		say(
			"columns: %ld iterations in %.3f s, %zu+%zu columns, exploitability %.6g%s",
			C.t,
			C.time,
			P[0].columns.size(),
			P[1].columns.size(),
			C.low,
			C.exact[0] && C.exact[1] ? "" : (" to " + std::to_string(C.high)).c_str()
		);

		for (int p = 0; p < 2; ++p)
			reach(P[p], P[p].average, rho[p]);

		print(out, 'v', {C.E.value[0], C.E.value[1]});
		print(out, 'e', {C.high});
		print(out, 's', rho[0]);
		print(out, 's', rho[1]);
	}

	if (fwrite(out.data(), 1, out.size(), stdout) != out.size())
		die("cannot write");

	return 0;
}
