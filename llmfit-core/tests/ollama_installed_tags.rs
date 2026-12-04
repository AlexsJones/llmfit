use llmfit_core::providers::OllamaProvider;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

const TEST_NAME: &str = "ollama_installed_models_counted_returns_only_api_tags";
const FIXTURE_CHILD: &str = "LLMFIT_OLLAMA_TAG_FIXTURE_CHILD";
const TAGS_BODY: &str =
    r#"{"models":[{"name":"q38-iq2:latest","size":1,"details":{"parameter_size":"27.3B"}}]}"#;

#[test]
fn ollama_installed_models_counted_returns_only_api_tags() {
    if std::env::var_os(FIXTURE_CHILD).is_some() {
        let (tags, count) = OllamaProvider::new().installed_models_counted();
        let mut tags: Vec<_> = tags.into_iter().collect();
        tags.sort();
        println!("{count}:{tags:?}");
        return;
    }

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind Ollama fixture");
    listener
        .set_nonblocking(true)
        .expect("make fixture listener nonblocking");
    let address = listener.local_addr().expect("read fixture address");
    let server = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(10);
        let (mut stream, _) = loop {
            match listener.accept() {
                Ok(connection) => break connection,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline, "Ollama client did not connect");
                    thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("accept Ollama fixture request: {error}"),
            }
        };
        stream
            .set_nonblocking(false)
            .expect("make fixture stream blocking");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set fixture read timeout");
        let mut request = String::new();
        let mut reader = BufReader::new(stream.try_clone().expect("clone fixture stream"));
        reader
            .read_line(&mut request)
            .expect("read fixture request line");
        assert!(
            request.starts_with("GET /api/tags "),
            "unexpected request: {request}"
        );
        loop {
            let mut header = String::new();
            reader.read_line(&mut header).expect("read fixture headers");
            if header == "\r\n" || header.is_empty() {
                break;
            }
        }
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            TAGS_BODY.len(),
            TAGS_BODY
        )
        .expect("write Ollama tags response");
    });

    let output = Command::new(std::env::current_exe().expect("find integration test binary"))
        .args(["--exact", TEST_NAME, "--nocapture"])
        .env("OLLAMA_HOST", format!("http://{address}"))
        .env(FIXTURE_CHILD, "1")
        .output()
        .expect("run the provider assertion against the fixture");
    server.join().expect("serve Ollama fixture");
    assert!(
        output.status.success(),
        "child assertion failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let actual = stdout
        .lines()
        .find(|line| line.starts_with("1:["))
        .unwrap_or("");
    assert_eq!(actual, "1:[\"q38-iq2:latest\"]");
}
