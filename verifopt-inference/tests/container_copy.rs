use verifopt_inference::containers::*;

#[test]
fn f32_bits_and_empty() {
    let data = [0, 1, 0x80000000, 0x7f800000, 0xff800000, 0x7fc01234, 0xff801234].map(f32::from_bits);
    for start in 0..=data.len() {
        let values = &data[start..];
        let reference: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(encode_f32_to_dtype_bytes(values, GGML_F32).unwrap(), reference);
    }
}

#[test]
fn borrowed_metadata_retains_order_and_last_value() {
    let path = std::env::temp_dir().join(format!("gguf-copy-{}.gguf", std::process::id()));
    let read = |kvs: &[GgufKvRaw]| {
        write_gguf_v3(&path, kvs, &[], 32).unwrap();
        let model = parse_gguf(&path).unwrap();
        for (a, b) in kvs.iter().zip(&model.gguf_kvs) {
            assert_eq!(a.key, b.key);
            assert_eq!(a.raw_type_and_value, b.raw_type_and_value);
        }
        model.meta_hash
    };
    let a = read(&[make_gguf_kv_u32("z", 0), make_gguf_kv_str("a", "hello"), make_gguf_kv_u32("z", 9)]);
    let b = read(&[make_gguf_kv_u32("z", 9), make_gguf_kv_str("a", "hello")]);
    std::fs::remove_file(path).unwrap();
    assert_eq!(a, b);
}
