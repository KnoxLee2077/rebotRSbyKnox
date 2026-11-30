//! rebot-estop-guard — offline software hotkey proxy + heartbeat diagnostic
//! (task book 20261129-03 T3). Foreground binary managed by L5 checkers only;
//! NOT a system service. Reads evdev keyboards (or synthetic injected events),
//! forwards a real Ctrl+Space chord once per press as
//! `REBOT_ESTOP:Ctrl+Space(rust-evdev)` UDP, and emits heartbeat/diagnostic
//! lines on an inherited socketpair fd. Never opens CAN sockets, never sends
//! signals, never claims safety coverage for a dead main process.

use std::collections::HashMap;
use std::io::Write;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::{Duration, Instant};

const EV_KEY: u16 = 0x01;
const KEY_LEFTCTRL: u16 = 29;
const KEY_RIGHTCTRL: u16 = 97;
const KEY_SPACE: u16 = 57;
const EV_SIZE: usize = 24;
const UDP_MSG: &[u8] = b"REBOT_ESTOP:Ctrl+Space(rust-evdev)";
const PROTO_VERSION: &str = "v1";

struct Args {
    udp_host: String,
    udp_port: u16,
    hb_fd: Option<RawFd>,
    inject: Vec<String>,
    scan_interval: Duration,
    heartbeat: Duration,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        udp_host: "127.0.0.1".to_string(),
        udp_port: 47811,
        hb_fd: None,
        inject: Vec::new(),
        scan_interval: Duration::from_millis(2000),
        heartbeat: Duration::from_millis(100),
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--udp-host" => a.udp_host = it.next().ok_or("--udp-host needs value")?,
            "--udp-port" => {
                a.udp_port = it
                    .next()
                    .ok_or("--udp-port needs value")?
                    .parse()
                    .map_err(|_| "bad --udp-port")?
            }
            "--hb-fd" => {
                a.hb_fd = Some(
                    it.next()
                        .ok_or("--hb-fd needs value")?
                        .parse()
                        .map_err(|_| "bad --hb-fd")?,
                )
            }
            "--inject" => a.inject.push(it.next().ok_or("--inject needs path")?),
            "--scan-interval-ms" => {
                a.scan_interval = Duration::from_millis(
                    it.next()
                        .ok_or("--scan-interval-ms needs value")?
                        .parse()
                        .map_err(|_| "bad --scan-interval-ms")?,
                )
            }
            "--heartbeat-ms" => {
                a.heartbeat = Duration::from_millis(
                    it.next()
                        .ok_or("--heartbeat-ms needs value")?
                        .parse()
                        .map_err(|_| "bad --heartbeat-ms")?,
                )
            }
            "-h" | "--help" => {
                println!("rebot-estop-guard [--udp-host IP] [--udp-port N] [--hb-fd N] [--inject PATH]... [--scan-interval-ms N] [--heartbeat-ms N]");
                std::process::exit(0);
            }
            other => return Err(format!("unknown arg {other}")),
        }
    }
    if a.heartbeat.is_zero() {
        return Err("--heartbeat-ms must be > 0".into());
    }
    Ok(a)
}

struct Dev {
    fd: RawFd,
    name: String,
    /// bitmask of held ctrl keys (bit 0 = left ctrl, bit 1 = right ctrl)
    ctrls: u32,
    space_held: bool,
}

#[inline]
fn ctrl_bit(code: u16) -> u32 {
    match code {
        KEY_LEFTCTRL => 1u32 << 0,
        KEY_RIGHTCTRL => 1u32 << 1,
        _ => 0,
    }
}

#[inline]
fn keybit_has(bits: &[u8], code: u16) -> bool {
    let idx = (code as usize) / 8;
    let bit = (code as usize) % 8;
    bits.get(idx).map(|b| (b >> bit) & 1 == 1).unwrap_or(false)
}

struct Guard {
    devs: HashMap<RawFd, Dev>,
    denied: Vec<String>,
    udp: RawFd,
    udp_addr: libc::sockaddr_in,
    fired_total: u64,
}

fn evdev_keybit_support(fd: RawFd) -> bool {
    // EVIOCGBIT(EV_KEY, 16) -> 128 key bits (covers KEY_LEFTCTRL=29, KEY_SPACE=57, KEY_RIGHTCTRL=97).
    unsafe {
        let mut bits = [0u8; 16];
        let r = libc::ioctl(
            fd,
            ev_ioc_gbit(EV_KEY as u32, bits.len() as u32),
            bits.as_mut_ptr(),
        );
        if r < 0 {
            return false;
        }
        keybit_has(&bits, KEY_SPACE)
            && (keybit_has(&bits, KEY_LEFTCTRL) || keybit_has(&bits, KEY_RIGHTCTRL))
    }
}

fn ev_ioc_gbit(ev_type: u32, len: u32) -> u64 {
    // linux: EVIOCGBIT(ev,len) = _IOC(_IOC_READ,'E',0x20+ev,len)
    // _IOC(dir,type,nr,size) = dir<<30 | type<<8 | nr | size<<16
    ((2u64) << 30) | ((b'E' as u64) << 8) | (0x20 + ev_type) as u64 | ((len as u64) << 16)
}

fn parse_ipv4(s: &str) -> Option<libc::in_addr> {
    let mut addr: libc::in_addr = unsafe { std::mem::zeroed() };
    let mut parts = [0u8; 4];
    let mut n = 0;
    for (i, p) in s.split('.').enumerate() {
        if i >= 4 {
            return None;
        }
        if p.is_empty() || p.len() > 3 || !p.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        parts[i] = p.parse().ok()?;
        n += 1;
    }
    if n != 4 {
        return None;
    }
    // s_addr must hold the address bytes in network order; from_ne_bytes keeps
    // the octets in memory order regardless of host endianness.
    addr.s_addr = u32::from_ne_bytes(parts);
    Some(addr)
}

fn scan_keyboards() -> Vec<String> {
    // Mirror utils/estop.py::_keyboard_event_nodes: /proc/bus/input/devices
    // blocks; need "kbd" handler, EV bit1 (EV_KEY), KEY bit KEY_SPACE.
    let mut nodes = Vec::new();
    let text = match std::fs::read_to_string("/proc/bus/input/devices") {
        Ok(t) => t,
        Err(_) => return nodes,
    };
    for block in text.split("\n\n") {
        let mut handlers = "";
        let mut ev = "";
        let mut key = "";
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("H: Handlers=") {
                handlers = rest.trim();
            } else if let Some(rest) = line.strip_prefix("B: EV=") {
                ev = rest.trim();
            } else if let Some(rest) = line.strip_prefix("B: KEY=") {
                key = rest.trim();
            }
        }
        if !handlers.split_whitespace().any(|h| h == "kbd") || key.is_empty() {
            continue;
        }
        let ev_ok = u64::from_str_radix(ev, 16).map(|v| v & 2 != 0).unwrap_or(false);
        if !ev_ok {
            continue;
        }
        // KEY= hex words, last word is least-significant 64 bits; bit 57 -> space.
        let last = key.split_whitespace().last().unwrap_or("");
        let key_ok = u64::from_str_radix(last, 16)
            .map(|v| (v >> KEY_SPACE) & 1 == 1)
            .unwrap_or(false);
        if !key_ok {
            continue;
        }
        for h in handlers.split_whitespace() {
            if let Some(evname) = h.strip_prefix("event") {
                let _ = evname;
                nodes.push(format!("/dev/input/{h}"));
            }
        }
    }
    nodes
}

fn open_dev(path: &str, inject: bool) -> Option<RawFd> {
    let p = Path::new(path);
    let mut oo = std::fs::OpenOptions::new();
    oo.read(true).custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC);
    if inject {
        // FIFOs must be O_RDWR or the open blocks until a peer appears;
        // regular files stay O_RDONLY.
        let is_fifo = std::fs::metadata(p)
            .map(|m| {
                use std::os::unix::fs::FileTypeExt;
                m.file_type().is_fifo()
            })
            .unwrap_or(false);
        if is_fifo {
            oo.write(true);
        }
    }
    match oo.open(p) {
        Ok(f) => {
            // leak the File so the RawFd stays valid for the process lifetime
            // of this device entry; we close via libc::close on removal.
            let fd = f.as_raw_fd();
            std::mem::forget(f);
            Some(fd)
        }
        Err(_) => None,
    }
}

fn epoll_add(ep: RawFd, fd: RawFd) {
    unsafe {
        let mut ev = libc::epoll_event {
            events: (libc::EPOLLIN | libc::EPOLLRDHUP | libc::EPOLLHUP | libc::EPOLLERR) as u32,
            u64: fd as u64,
        };
        libc::epoll_ctl(ep, libc::EPOLL_CTL_ADD, fd, &mut ev);
    }
}

fn epoll_del(ep: RawFd, fd: RawFd) {
    unsafe {
        libc::epoll_ctl(ep, libc::EPOLL_CTL_DEL, fd, std::ptr::null_mut());
    }
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("rebot-estop-guard: {e}");
            std::process::exit(2);
        }
    };

    // heartbeat fd -> File for line writes
    let mut hb_file: Option<std::fs::File> = args.hb_fd.map(|fd| unsafe {
        // duplicate so we never close the parent's fd number semantics wrongly;
        // actually just wrap the inherited fd directly.
        use std::os::unix::io::FromRawFd;
        std::fs::File::from_raw_fd(fd)
    });
    let hb_write = |f: &mut Option<std::fs::File>, msg: &str| -> bool {
        if let Some(file) = f.as_mut() {
            if file.write_all(msg.as_bytes()).and_then(|_| file.write_all(b"\n")).and_then(|_| file.flush()).is_err() {
                return false;
            }
        }
        true
    };

    // UDP socket
    let udp = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM | libc::SOCK_CLOEXEC, 0) };
    if udp < 0 {
        eprintln!("rebot-estop-guard: socket() failed");
        std::process::exit(2);
    }
    let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
    addr.sin_family = libc::AF_INET as u16;
    addr.sin_port = args.udp_port.to_be();
    match parse_ipv4(&args.udp_host) {
        Some(inaddr) => addr.sin_addr = inaddr,
        None => {
            eprintln!("rebot-estop-guard: --udp-host must be an IPv4 literal, got {}", args.udp_host);
            unsafe { libc::close(udp) };
            std::process::exit(2);
        }
    }

    let ep = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
    if ep < 0 {
        eprintln!("rebot-estop-guard: epoll_create1 failed");
        std::process::exit(2);
    }

    // versioned handshake line
    if !hb_write(&mut hb_file, &format!("GUARD_READY {PROTO_VERSION}")) {
        unsafe { libc::close(ep); libc::close(udp) };
        std::process::exit(0);
    }

    let mut g = Guard {
        devs: HashMap::new(),
        denied: Vec::new(),
        udp,
        udp_addr: addr,
        fired_total: 0,
    };

    // open inject paths first (injection mode -> no real evdev scan)
    for path in &args.inject {
        match open_dev(path, true) {
            Some(fd) => {
                epoll_add(ep, fd);
                g.devs.insert(fd, Dev { fd, name: path.clone(), ctrls: 0, space_held: false });
            }
            None => {
                hb_write(&mut hb_file, &format!("DIAG inject_open_failed {path}"));
            }
        }
    }

    let inject_mode = !args.inject.is_empty();
    let mut last_scan = Instant::now() - args.scan_interval; // scan immediately
    let t0 = Instant::now();
    let mut last_hb = Instant::now();
    let mut evbuf = vec![0u8; EV_SIZE * 128];

    loop {
        // heartbeat
        if last_hb.elapsed() >= args.heartbeat {
            last_hb = Instant::now();
            let ms = t0.elapsed().as_millis();
            if !hb_write(&mut hb_file, &format!("HB {ms}")) {
                break; // parent gone -> orderly exit
            }
        }
        // periodic rescan
        if last_scan.elapsed() >= args.scan_interval {
            last_scan = Instant::now();
            if !inject_mode {
                for path in scan_keyboards() {
                    if g.devs.values().any(|d| d.name == path) {
                        continue;
                    }
                    match open_dev(&path, false) {
                        Some(fd) => {
                            // capability double-check (keyboard with space)
                            if evdev_keybit_support(fd) {
                                epoll_add(ep, fd);
                                g.devs.insert(fd, Dev { fd, name: path.clone(), ctrls: 0, space_held: false });
                            } else {
                                unsafe { libc::close(fd) };
                            }
                        }
                        None => {
                            if !g.denied.contains(&path) {
                                g.denied.push(path.clone());
                                hb_write(&mut hb_file, &format!("DIAG evdev_denied {path}"));
                            }
                        }
                    }
                }
            } else {
                // re-open inject fds that were removed on EOF
                for path in &args.inject {
                    if g.devs.values().any(|d| d.name == *path) {
                        continue;
                    }
                    if let Some(fd) = open_dev(path, true) {
                        epoll_add(ep, fd);
                        g.devs.insert(fd, Dev { fd, name: path.clone(), ctrls: 0, space_held: false });
                    }
                }
            }
        }

        // epoll wait up to heartbeat interval
        let timeout_ms = args.heartbeat.as_millis().min(100) as i32;
        let mut events = [libc::epoll_event { events: 0, u64: 0 }; 32];
        let nev = unsafe { libc::epoll_wait(ep, events.as_mut_ptr(), 32, timeout_ms) };
        if nev < 0 {
            if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            break;
        }
        for ev in events.iter().take(nev.max(0) as usize) {
            let fd = ev.u64 as RawFd;
            let is_dev = g.devs.contains_key(&fd);
            if !is_dev {
                continue;
            }
            loop {
                let n = unsafe { libc::read(fd, evbuf.as_mut_ptr() as *mut libc::c_void, evbuf.len()) };
                if n > 0 {
                    let data = &evbuf[..n as usize];
                    parse_events_scoped(data, &mut g, fd);
                    if (n as usize) < evbuf.len() {
                        break;
                    }
                    continue;
                }
                if n < 0 {
                    let err = std::io::Error::last_os_error().raw_os_error();
                    if err == Some(libc::EINTR) {
                        continue;
                    }
                    if err == Some(libc::EAGAIN) || err == Some(libc::EWOULDBLOCK) {
                        break;
                    }
                }
                // n == 0 (unplug / EOF) or fatal read error: close & drop device;
                // rescan re-adds inject fds or replugged keyboards.
                epoll_del(ep, fd);
                g.devs.remove(&fd);
                unsafe { libc::close(fd) };
                break;
            }
        }
    }

    // cleanup: close only fds we opened
    for (_, d) in g.devs.drain() {
        unsafe { libc::close(d.fd) };
    }
    unsafe {
        libc::close(ep);
        libc::close(udp);
    }
}

fn parse_events_scoped(buf: &[u8], g: &mut Guard, dev_fd: RawFd) {
    let mut off = 0usize;
    while off + EV_SIZE <= buf.len() {
        let etype = u16::from_le_bytes([buf[off + 16], buf[off + 17]]);
        let code = u16::from_le_bytes([buf[off + 18], buf[off + 19]]);
        let value = i32::from_le_bytes([buf[off + 20], buf[off + 21], buf[off + 22], buf[off + 23]]);
        off += EV_SIZE;
        if etype != EV_KEY {
            continue;
        }
        let mut fire = false;
        if let Some(dev) = g.devs.get_mut(&dev_fd) {
            match code {
                KEY_LEFTCTRL | KEY_RIGHTCTRL => {
                    let bit = ctrl_bit(code);
                    if value != 0 {
                        dev.ctrls |= bit;
                    } else {
                        dev.ctrls &= !bit;
                    }
                }
                KEY_SPACE => {
                    if value == 1 && !dev.space_held {
                        dev.space_held = true;
                        if g.devs.values().any(|d| d.ctrls != 0) {
                            fire = true;
                        }
                    } else if value == 0 {
                        dev.space_held = false;
                    }
                }
                _ => {}
            }
        }
        if fire {
            g.fired_total += 1;
            if g.udp >= 0 {
                unsafe {
                    let sa = &g.udp_addr;
                    libc::sendto(
                        g.udp,
                        UDP_MSG.as_ptr() as *const libc::c_void,
                        UDP_MSG.len(),
                        0,
                        sa as *const libc::sockaddr_in as *const libc::sockaddr,
                        std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_ev(etype: u16, code: u16, value: i32) -> [u8; EV_SIZE] {
        let mut buf = [0u8; EV_SIZE];
        buf[16..18].copy_from_slice(&etype.to_le_bytes());
        buf[18..20].copy_from_slice(&code.to_le_bytes());
        buf[20..24].copy_from_slice(&value.to_le_bytes());
        buf
    }

    fn test_guard(devs: Vec<(RawFd, &str)>, udp: RawFd, udp_addr: libc::sockaddr_in) -> Guard {
        let mut map = HashMap::new();
        for (fd, name) in devs {
            map.insert(
                fd,
                Dev {
                    fd,
                    name: name.to_string(),
                    ctrls: 0,
                    space_held: false,
                },
            );
        }
        Guard {
            devs: map,
            denied: Vec::new(),
            udp,
            udp_addr,
            fired_total: 0,
        }
    }

    #[test]
    fn ctrl_bit_and_rightctrl_chord_no_overflow() {
        let zaddr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
        let mut g = test_guard(vec![(10, "kbd0")], -1, zaddr);
        let mut stream = Vec::new();
        // RightCtrl down (code=97, used to panic in debug via 1u32 << 97),
        // Space down, autorepeat (value=2), Space up, Space down again -> 2 fires,
        // RightCtrl up, Space down -> still 2 fires.
        for &(c, v) in &[
            (KEY_RIGHTCTRL, 1),
            (KEY_SPACE, 1),
            (KEY_SPACE, 2),
            (KEY_SPACE, 2),
            (KEY_SPACE, 0),
            (KEY_SPACE, 1),
            (KEY_SPACE, 0),
            (KEY_RIGHTCTRL, 0),
            (KEY_SPACE, 1),
            (KEY_SPACE, 0),
        ] {
            stream.extend_from_slice(&pack_ev(EV_KEY, c, v));
        }
        parse_events_scoped(&stream, &mut g, 10);
        assert_eq!(g.fired_total, 2);
        assert_eq!(g.devs.get(&10).unwrap().ctrls, 0);
        assert!(!g.devs.get(&10).unwrap().space_held);
    }

    #[test]
    fn cross_device_ctrl_space() {
        let zaddr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
        let mut g = test_guard(vec![(10, "kbd_a"), (11, "kbd_b")], -1, zaddr);
        parse_events_scoped(&pack_ev(EV_KEY, KEY_LEFTCTRL, 1), &mut g, 10);
        parse_events_scoped(&pack_ev(EV_KEY, KEY_SPACE, 1), &mut g, 11);
        assert_eq!(g.fired_total, 1);
        parse_events_scoped(&pack_ev(EV_KEY, KEY_SPACE, 0), &mut g, 11);
        parse_events_scoped(&pack_ev(EV_KEY, KEY_LEFTCTRL, 0), &mut g, 10);
        parse_events_scoped(&pack_ev(EV_KEY, KEY_SPACE, 1), &mut g, 11);
        assert_eq!(g.fired_total, 1);
    }

    #[test]
    fn ev_ioc_gbit_and_keybit_has_16bytes() {
        // Linux _IOC(_IOC_READ=2, 'E', 0x20 + 1, 16)
        let req = ev_ioc_gbit(EV_KEY as u32, 16);
        assert_eq!((req >> 30) & 3, 2);
        assert_eq!((req >> 8) & 0xff, b'E' as u64);
        assert_eq!(req & 0xff, 0x21);
        assert_eq!((req >> 16) & 0x3fff, 16);

        let mut bits = [0u8; 16];
        bits[(KEY_SPACE as usize) / 8] |= 1u8 << (KEY_SPACE % 8);
        bits[(KEY_RIGHTCTRL as usize) / 8] |= 1u8 << (KEY_RIGHTCTRL % 8);
        assert!(keybit_has(&bits, KEY_SPACE));
        assert!(keybit_has(&bits, KEY_RIGHTCTRL));
        assert!(!keybit_has(&bits, KEY_LEFTCTRL));
        assert!(!keybit_has(&bits, 200));
    }

    #[test]
    fn parse_ipv4_validation() {
        assert!(parse_ipv4("127.0.0.1").is_some());
        assert!(parse_ipv4("192.168.1.254").is_some());
        assert!(parse_ipv4("256.0.0.1").is_none());
        assert!(parse_ipv4("127.0.0").is_none());
        assert!(parse_ipv4("127.0.0.1.2").is_none());
        assert!(parse_ipv4("127.0.0.+1").is_none());
    }

    #[test]
    fn udp_loopback_emit_on_chord() {
        let rx = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        rx.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        let port = rx.local_addr().unwrap().port();
        let udp = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM | libc::SOCK_CLOEXEC, 0) };
        assert!(udp >= 0);
        let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
        addr.sin_family = libc::AF_INET as u16;
        addr.sin_port = port.to_be();
        addr.sin_addr = parse_ipv4("127.0.0.1").unwrap();
        let mut g = test_guard(vec![(1, "kbd")], udp, addr);
        let mut stream = Vec::new();
        stream.extend_from_slice(&pack_ev(EV_KEY, KEY_RIGHTCTRL, 1));
        stream.extend_from_slice(&pack_ev(EV_KEY, KEY_SPACE, 1));
        parse_events_scoped(&stream, &mut g, 1);
        let mut buf = [0u8; 64];
        let (n, _) = rx.recv_from(&mut buf).unwrap();
        assert_eq!(&buf[..n], UDP_MSG);
        unsafe { libc::close(udp) };
    }
}
