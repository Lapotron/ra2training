//! One reverse index per observed map. A changed shroud sample only affects
//! cells whose first or second native lattice index names that sample.
#[derive(Default)]
pub struct Delta {
    head: Vec<u32>,
    next: Vec<u32>,
    old: Vec<u8>,
    current: bool,
    pub visits: u64,
    pub hits: u64,
}

fn cell(pair:[u32;2], flags:&[u8], lit:u8) -> u8 {
    let sample = |i:u32| {
        let f = flags.get(i as usize).copied().unwrap_or_default();
        (f & 1) | (u8::from(f & lit != 0 && f & 0x44 == 0)<<1)
    };
    sample(pair[0]) | sample(pair[1])
}

impl Delta {
    pub fn update(&mut self, pairs:&[[u32;2]], flags:&[u8], fog:bool, reset:bool, output:&mut [u8]) {
        let lit = if fog {2} else {1};
        if reset || self.old.len()!=flags.len() || self.current!=fog {
            self.head.clear();
            self.head.resize(flags.len(), u32::MAX);
            self.next.clear();
            self.next.resize(2*pairs.len(), u32::MAX);
            for (i, &pair) in pairs.iter().enumerate() {
                for (j, src) in pair.into_iter().enumerate() {
                    if let Some(head) = self.head.get_mut(src as usize) {
                        let edge = 2*i+j;
                        self.next[edge] = *head;
                        *head = edge as u32;
                    }
                }
                output[i] = cell(pair, flags, lit);
            }
            self.current=fog;
            self.visits += pairs.len() as u64;
            self.old.clear();
            self.old.extend_from_slice(flags);
            return;
        }
        let before=self.visits;
        let mask=0x45|lit;
        let repeated=u64::from_le_bytes([mask;8]);
        let mut refresh=|src:usize| {
            let mut edge=self.head[src];
            while edge!=u32::MAX {
                let i=edge as usize/2;
                output[i]=cell(pairs[i],flags,lit);
                self.visits+=1;
                edge=self.next[edge as usize];
            }
        };
        // Skip groups of eight unchanged cells. A repeated projected index
        // can safely be refreshed twice, always using this callback's plane.
        let (groups, tail) = flags.as_chunks::<8>();
        let (old, rest) = self.old.as_chunks_mut::<8>();
        for (block,(f,prior)) in groups.iter().zip(old).enumerate() {
            let diff=(u64::from_le_bytes(*f)^u64::from_le_bytes(*prior))&repeated;
            if diff==0 { continue; }
            let mut pending=diff;
            while pending!=0 {
                let j=pending.trailing_zeros() as usize/8;
                refresh(block*8+j);
                pending &= !(255u64<<(j*8));
            }
            *prior=*f;
        }
        for (j,(&f,prior)) in tail.iter().zip(rest).enumerate() {
            if (f^*prior)&mask!=0 { refresh(8*groups.len()+j); *prior=f; }
        }
        self.hits+=u64::from(before==self.visits);
    }
}

#[test]
fn incremental_preserves_exact_visibility() {
    let mut d=Delta::default();
    for n in [1usize, 3, 8, 31, 45, 231, 4097] {
        let mut f=vec![0u8;n];
        let pairs:Vec<_>=(0..n as u32).map(|i|[i,if i%2==0{i/3}else{u32::MAX}]).collect();
        let mut result=vec![0u8;n];
        for i in 0..256 {
            let fog=i%11<=5;
            f[(11*i+1)%n]^=i as u8;
            f[(3*i+29)%n]=255-i as u8;
            for _ in 0..2 {
                d.update(&pairs,&f,fog,i==0,&mut result);
                for (&pair,&got) in pairs.iter().zip(&result) {
                    assert_eq!(got,cell(pair,&f,if fog {2} else {1}));
                }
            }
        }
    }
}
