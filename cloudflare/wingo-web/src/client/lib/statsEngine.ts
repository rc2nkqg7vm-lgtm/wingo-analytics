export interface PublicDraw {
	period: string;
	number: number;
	big_small: string;
	color: string;
}

export interface ResearchAuditSummary {
	total: number;
	bigCount: number;
	smallCount: number;
	bigPct: number;
	smallPct: number;
	digitCounts: number[];
	colorCounts: { red: number; green: number; violet: number };
	digitMean: number;
	chiSquareDigits: number;
	binomialZBigSmall: number;
	shannonEntropyBits: number;
	maxEntropyBits: number;
	entropyPct: number;
}

export interface DigitOmissionRow {
	digit: number;
	hits: number;
	currentOmission: number;
	meanGap: number;
	maxGap: number;
}

export interface SequenceRunSummary {
	totalRuns: number;
	longestBigRun: number;
	longestSmallRun: number;
	currentStreak: { label: string; length: number };
	transitionMatrix: {
		bigToBig: number;
		bigToSmall: number;
		smallToBig: number;
		smallToSmall: number;
	};
}

export function filterBeadDraws(
	draws: PublicDraw[],
	filter: "all" | "big" | "small" | "violet",
): PublicDraw[] {
	if (filter === "all") return draws;
	if (filter === "big") {
		return draws.filter((d) => String(d.big_small || "").toLowerCase() === "big");
	}
	if (filter === "small") {
		return draws.filter((d) => String(d.big_small || "").toLowerCase() === "small");
	}
	return draws.filter(
		(d) => d.number === 0 || d.number === 5 || String(d.color || "").toLowerCase().includes("violet"),
	);
}

export function computeResearchAudit(draws: PublicDraw[]): ResearchAuditSummary {
	const digitCounts = Array.from({ length: 10 }, () => 0);
	const colorCounts = { red: 0, green: 0, violet: 0 };
	const total = draws.length;
	const maxEntropyBits = Math.log2(10);

	if (total === 0) {
		return {
			total: 0,
			bigCount: 0,
			smallCount: 0,
			bigPct: 0,
			smallPct: 0,
			digitCounts,
			colorCounts,
			digitMean: 0,
			chiSquareDigits: 0,
			binomialZBigSmall: 0,
			shannonEntropyBits: 0,
			maxEntropyBits,
			entropyPct: 0,
		};
	}

	let bigCount = 0;
	let smallCount = 0;
	let digitSum = 0;

	for (const d of draws) {
		if (Number.isInteger(d.number) && d.number >= 0 && d.number <= 9) {
			digitCounts[d.number] += 1;
			digitSum += d.number;
		}
		const bs = String(d.big_small || "").toLowerCase();
		if (bs === "big") bigCount += 1;
		else if (bs === "small") smallCount += 1;

		const col = String(d.color || "").toLowerCase();
		if (col.includes("red")) colorCounts.red += 1;
		if (col.includes("green")) colorCounts.green += 1;
		if (col.includes("violet") || d.number === 0 || d.number === 5) colorCounts.violet += 1;
	}

	const expected = total / 10;
	let chiSquareDigits = 0;
	let shannonEntropyBits = 0;
	for (const c of digitCounts) {
		if (expected > 0) {
			chiSquareDigits += ((c - expected) * (c - expected)) / expected;
		}
		if (c > 0) {
			const p = c / total;
			shannonEntropyBits -= p * Math.log2(p);
		}
	}

	const bsTotal = bigCount + smallCount;
	const binomialZBigSmall =
		bsTotal > 0 ? (bigCount - bsTotal * 0.5) / Math.sqrt(bsTotal * 0.25) : 0;

	return {
		total,
		bigCount,
		smallCount,
		bigPct: (bigCount / total) * 100,
		smallPct: (smallCount / total) * 100,
		digitCounts,
		colorCounts,
		digitMean: digitSum / total,
		chiSquareDigits: Number(chiSquareDigits.toFixed(3)),
		binomialZBigSmall: Number(binomialZBigSmall.toFixed(3)),
		shannonEntropyBits: Number(shannonEntropyBits.toFixed(3)),
		maxEntropyBits: Number(maxEntropyBits.toFixed(3)),
		entropyPct: Number(((shannonEntropyBits / maxEntropyBits) * 100).toFixed(1)),
	};
}

export function computeDigitOmissions(draws: PublicDraw[]): DigitOmissionRow[] {
	const total = draws.length;
	return Array.from({ length: 10 }, (_, digit) => {
		const hitIndices: number[] = [];
		for (let i = 0; i < total; i += 1) {
			if (draws[i]?.number === digit) {
				hitIndices.push(i);
			}
		}
		const hits = hitIndices.length;
		if (hits === 0) {
			return { digit, hits: 0, currentOmission: total, meanGap: total, maxGap: total };
		}
		const currentOmission = total - 1 - hitIndices[hits - 1]!;
		const gaps: number[] = [];
		for (let j = 1; j < hits; j += 1) {
			gaps.push(hitIndices[j]! - hitIndices[j - 1]! - 1);
		}
		const meanGap = gaps.length > 0 ? gaps.reduce((a, b) => a + b, 0) / gaps.length : currentOmission;
		const maxGap = gaps.length > 0 ? Math.max(...gaps, currentOmission) : currentOmission;
		return {
			digit,
			hits,
			currentOmission,
			meanGap: Number(meanGap.toFixed(1)),
			maxGap,
		};
	});
}

export function computeSequenceRuns(draws: PublicDraw[]): SequenceRunSummary {
	const seq = draws
		.map((d) => (String(d.big_small || "").toLowerCase() === "big" ? "Big" : "Small"))
		.filter((v) => v === "Big" || v === "Small");

	const transitionMatrix = { bigToBig: 0, bigToSmall: 0, smallToBig: 0, smallToSmall: 0 };
	if (seq.length === 0) {
		return {
			totalRuns: 0,
			longestBigRun: 0,
			longestSmallRun: 0,
			currentStreak: { label: "-", length: 0 },
			transitionMatrix,
		};
	}

	let totalRuns = 1;
	let curLen = 1;
	let longestBigRun = seq[0] === "Big" ? 1 : 0;
	let longestSmallRun = seq[0] === "Small" ? 1 : 0;

	for (let i = 1; i < seq.length; i += 1) {
		const prev = seq[i - 1]!;
		const cur = seq[i]!;
		if (prev === "Big" && cur === "Big") transitionMatrix.bigToBig += 1;
		else if (prev === "Big" && cur === "Small") transitionMatrix.bigToSmall += 1;
		else if (prev === "Small" && cur === "Big") transitionMatrix.smallToBig += 1;
		else transitionMatrix.smallToSmall += 1;

		if (cur === prev) {
			curLen += 1;
		} else {
			totalRuns += 1;
			curLen = 1;
		}
		if (cur === "Big" && curLen > longestBigRun) longestBigRun = curLen;
		if (cur === "Small" && curLen > longestSmallRun) longestSmallRun = curLen;
	}

	return {
		totalRuns,
		longestBigRun,
		longestSmallRun,
		currentStreak: { label: seq[seq.length - 1]!, length: curLen },
		transitionMatrix,
	};
}
