use weyl_lean::{fusion::Contractions, lean::LeanProject};
use weyl_num::Cyclotomic;
use weyl_topo::string_net::ContractionStep::{EndCommutator, Product, ReverseProduct};

#[test]
fn kernel_compares_both_plaquette_orders_in_each_column() {
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let one = Cyclotomic::one(2);
    let minus = -&one;
    let mut cert = Contractions::default();
    {
        let mut emit = cert.record_steps(2);
        emit(Product(&[0], &minus, &minus));
        emit(ReverseProduct(&[0], &one, &one));
        emit(EndCommutator);
    }
    cert.verify().unwrap();
    // The terms cannot cancel across columns or across distinct output states.
    {
        let mut emit = cert.record_steps(2);
        emit(Product(&[0], &one, &one));
        emit(ReverseProduct(&[1], &one, &one));
        emit(EndCommutator);
        emit(ReverseProduct(&[0], &one, &one));
        emit(Product(&[1], &one, &one));
        emit(EndCommutator);
    }
    let error = cert.verify().unwrap_err();
    assert!(error.contains("is false"), "{error}");
}
