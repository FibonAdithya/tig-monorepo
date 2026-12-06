import sys, re
C = sys.argv[1]

def match_paren(s, i):
    # s[i] == '('; return index of matching ')'
    assert s[i] == '(', s[i:i+20]
    d = 0
    for j in range(i, len(s)):
        if s[j] == '(': d += 1
        elif s[j] == ')':
            d -= 1
            if d == 0: return j
    raise ValueError

def wrap_calls(s, start_pat, cat_fn, lo=0, hi=None, suffix_re=None):
    """Wrap each call expression starting with start_pat (ending at its matching paren,
    optionally followed by suffix_re) in t8timer::time(cat, &stream, || <expr>)."""
    out = []; pos = 0; n = 0
    hi = len(s) if hi is None else hi
    while True:
        i = s.find(start_pat, pos)
        if i < 0 or i >= hi: break
        if i < lo: out.append(s[pos:i+len(start_pat)]); pos = i + len(start_pat); continue
        p = s.find('(', i + len(start_pat) - 1)
        j = match_paren(s, p) + 1
        if suffix_re:
            m = re.compile(suffix_re).match(s, j)
            if m: j = m.end()
        expr = s[i:j]
        cat = cat_fn(expr)
        out.append(s[pos:i]); out.append(f't8timer::time("{cat}", &stream, || {expr})'); pos = j; n += 1
        hi += len(out[-1]) - len(expr)  # not used further
    out.append(s[pos:])
    return ''.join(out), n

def launch_expr_wrap(s, cat_fn, lo=0, hi=None):
    # pattern: 'stream\n<ws>.launch_builder(' ... '.launch(' cfg ')' -> wrap whole chain
    out = []; pos = 0; n = 0
    rx = re.compile(r'stream\s*\n\s*\.launch_builder\(')
    for m in rx.finditer(s):
        i = m.start()
        if i < lo or (hi is not None and i >= hi) or i < pos: continue
        k = s.find('.launch(', m.end())
        j = match_paren(s, k + len('.launch')) + 1
        expr = s[i:j]
        out.append(s[pos:i]); out.append(f't8timer::time("{cat_fn(expr)}", &stream, || -> Result<_> {{ Ok({expr}?) }})'); pos = j; n += 1
    out.append(s[pos:])
    return ''.join(out), n

TIMER = r'''
// T8 (uncommitted measurement patch): GPU time per call category, from CUDA events.
pub mod t8timer {
    use cudarc::driver::{sys::CUevent_flags, CudaStream};
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    pub static T: Mutex<BTreeMap<&'static str, (f64, u64)>> = Mutex::new(BTreeMap::new());
    pub fn time<R, F: FnOnce() -> R>(cat: &'static str, stream: &CudaStream, f: F) -> R {
        let s = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        let r = f();
        let e = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        let ms = s.elapsed_ms(&e).unwrap() as f64;
        let mut t = T.lock().unwrap();
        let x = t.entry(cat).or_insert((0.0, 0));
        x.0 += ms;
        x.1 += 1;
        r
    }
    pub fn dump(wall_ms: f64) {
        let t = T.lock().unwrap();
        let parts: Vec<String> = t.iter().map(|(k, v)| format!("\"{}\":[{:.4},{}]", k, v.0, v.1)).collect();
        eprintln!("T8EV {{\"wall_ms\":{:.3},{}}}", wall_ms, parts.join(","));
    }
}
'''

# --- challenge: evaluation path only
p = f"{C}/tig-challenges/src/cur_decomposition/mod.rs"; s = open(p).read()
lo = s.index("    fn fast_linking_matrix_device(")
hi = s.index("    pub fn evaluate_fast_fnorm(")
head, mid, tail = s[:lo], s[lo:hi], s[hi:]
mid, a = wrap_calls(mid, "cublas.gemm(", lambda e: "sgemm_challenge")
mid, b = wrap_calls(mid, "cublas_sys::cublasStrsm_v2(", lambda e: "other_cublas_challenge", suffix_re=r'\s*\.result\(\)')
mid, b2 = wrap_calls(mid, "cublas_sys::cublasSnrm2_v2(", lambda e: "other_cublas_challenge", suffix_re=r'\s*\.result\(\)')
mid, b3 = wrap_calls(mid, "cublas_sys::cublasSaxpy_v2(", lambda e: "other_cublas_challenge", suffix_re=r'\s*\.result\(\)')
mid, c = wrap_calls(mid, "thin_qr_with_r(", lambda e: "cusolver_challenge_thin_qr")
mid, d = launch_expr_wrap(mid, lambda e: "challenge_kernel")
print("challenge wraps: gemm", a, "strsm", b, "snrm2", b2, "saxpy", b3, "thin_qr", c, "launch", d)
s = head + mid + tail + TIMER
open(p, "w").write(s)

# --- algorithms
def alg(path, name):
    s = open(path).read()
    lo = 0
    s, a = wrap_calls(s, "cublas.gemm(", lambda e: "sgemm")
    s, b = wrap_calls(s, "cublas_sys::cublasSgeam(", lambda e: "other_cublas", suffix_re=r'\s*\.result\(\)')
    s, c = wrap_calls(s, "cusolver_sys::cusolverDn", lambda e: "cusolver")
    s, d = launch_expr_wrap(s, lambda e: "alg_kernel" if "gaussian" in e.split(')')[0] else "challenge_kernel")
    s, e = wrap_calls(s, "challenge.evaluate_fast_fnorm(", lambda e: "total_evaluate_fast_fnorm")
    print(name, "wraps: gemm", a, "geam", b, "cusolver", c, "launch", d, "evalfnorm", e)
    # rename solve_challenge and add a wrapper that dumps the totals
    assert s.count("pub fn solve_challenge(") == 1
    s = s.replace("pub fn solve_challenge(", "fn t8_solve_challenge_inner(")
    s += '''
pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    module: Arc<CudaModule>,
    stream: Arc<CudaStream>,
    prop: &cudaDeviceProp,
) -> anyhow::Result<()> {
    let t0 = std::time::Instant::now();
    let st = stream.clone();
    let r = t8timer::time("total_solve", &st, || {
        t8_solve_challenge_inner(challenge, save_solution, hyperparameters, module, stream, prop)
    });
    t8timer::dump(t0.elapsed().as_secs_f64() * 1e3);
    r
}
'''
    open(path, "w").write(s)
alg(f"{C}/tig-algorithms/src/cur_decomposition/sketchy/mod.rs", "sketchy")
alg(f"{C}/tig-algorithms/src/cur_decomposition/simple_rand/mod.rs", "simple_rand")
