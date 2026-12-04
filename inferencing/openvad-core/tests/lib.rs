// Copyright (c) 2026 Lukas Hirsch
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use openvad_core::{Error, linear, load_f32};
use safetensors::{Dtype, serialize, tensor::TensorView};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../fixtures/smoke/linear.safetensors"
);

#[test]
fn linear_matches_pytorch_fixture() {
    let bytes = std::fs::read(FIXTURE).unwrap();
    let (_, w) = load_f32(&bytes, "weight").unwrap();
    let (_, b) = load_f32(&bytes, "bias").unwrap();
    let (shape, x) = load_f32(&bytes, "input").unwrap();
    let (expected_shape, expected) = load_f32(&bytes, "expected").unwrap();
    // Literals: a decoding bug hits both sides, and big-endian turns every value into about 0, inside the tolerance.
    assert_eq!(expected_shape, [3, 2]);
    assert_eq!(expected, [6.125, -1.5, 1.0, 0.0, 0.4375, 0.5]);
    let out = linear(&x, &w, &b, shape[1]);
    assert_eq!(out.len(), expected.len());
    for (o, e) in out.iter().zip(&expected) {
        assert!((o - e).abs() <= 1e-6, "{o} vs {e}");
    }
}

// ADR 0026: each multiply-add is fused, so the product is not rounded before the sum.
#[test]
fn linear_fuses_each_multiply_add_in_feature_order() {
    let a = 1.0 + 2.0_f32.powi(-12);
    // a * a = 1 + 2^-11 + 2^-24 is not an f32; a separate multiply rounds the 2^-24 away and gives 0.
    let out = linear(&[1.0, a], &[-(1.0 + 2.0_f32.powi(-11)), a], &[0.0], 2);
    assert_eq!(out, [2.0_f32.powi(-24)]);
}

// A weight file exported as float64 must not decode as twice as many garbage floats.
#[test]
fn load_f32_rejects_a_tensor_of_another_dtype() {
    let data = [0u8; 16];
    let view = TensorView::new(Dtype::F64, vec![2], &data).unwrap();
    let bytes = serialize([("w", view)], None).unwrap();
    assert!(matches!(load_f32(&bytes, "w"), Err(Error::NotF32(name)) if name == "w"));
}

#[test]
fn load_f32_reports_an_absent_tensor_and_garbage_bytes_as_safetensors_errors() {
    let data = [0u8; 4];
    let view = TensorView::new(Dtype::F32, vec![1], &data).unwrap();
    let bytes = serialize([("w", view)], None).unwrap();
    assert!(matches!(
        load_f32(&bytes, "absent"),
        Err(Error::SafeTensors(_))
    ));
    assert!(matches!(
        load_f32(b"not safetensors", "w"),
        Err(Error::SafeTensors(_))
    ));
}

#[test]
fn errors_display_what_went_wrong_and_name_their_source() {
    assert_eq!(
        Error::NotF32("w".to_owned()).to_string(),
        "tensor `w` is not float32"
    );
    assert!(std::error::Error::source(&Error::NotF32("w".to_owned())).is_none());
    let error = load_f32(b"not safetensors", "w").unwrap_err();
    assert!(error.to_string().starts_with("safetensors error: "));
    assert!(std::error::Error::source(&error).is_some());
}

#[test]
#[should_panic(expected = "in_features must be positive")]
fn linear_panics_without_input_features() {
    let _ = linear(&[], &[], &[], 0);
}

#[test]
#[should_panic(expected = "weight length mismatch")]
fn linear_panics_when_the_weight_and_the_bias_disagree() {
    let _ = linear(&[1.0, 2.0], &[1.0, 2.0, 3.0], &[0.0], 2);
}
