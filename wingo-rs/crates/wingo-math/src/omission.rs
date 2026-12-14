use wingo_core::{CanonicalRecord, temporal::annotate_contiguity};

pub fn compute_omission_matrix(numbers: &[u8], contig_breaks: &[bool]) -> Vec<[u32; 10]> {
    let n = numbers.len();
    let mut out = vec![[0u32; 10]; n];
    let mut current = [0u32; 10];

    for i in 0..n {
        if i < contig_breaks.len() && contig_breaks[i] {
            current.fill(0);
        }
        let hit = numbers[i] as usize;
        for (d, cnt) in current.iter_mut().enumerate() {
            if d == hit {
                *cnt = 0;
            } else {
                *cnt += 1;
            }
        }
        out[i] = current;
    }
    out
}

pub fn compute_omission_for_records(records: &[CanonicalRecord]) -> Vec<[u32; 10]> {
    let contig = annotate_contiguity(records);
    let nums: Vec<u8> = records.iter().map(|r| r.number).collect();
    let breaks: Vec<bool> = contig.is_contiguous_prev.iter().map(|&c| !c).collect();
    compute_omission_matrix(&nums, &breaks)
}
