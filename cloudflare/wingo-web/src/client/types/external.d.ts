declare module "spectral.js" {
	export class Color {
		constructor(hexOrRgb: string | number[]);
		toString(): string;
	}
	export function mix(...stops: Array<[Color, number]>): Color;
	export function palette(start: Color, end: Color, steps: number): Color[];
	export function gradient(t: number, ...stops: Array<[Color, number]>): Color;
	const spectral: {
		Color: typeof Color;
		mix: typeof mix;
		palette: typeof palette;
		gradient: typeof gradient;
	};
	export default spectral;
}
