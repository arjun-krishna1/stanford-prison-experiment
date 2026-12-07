// Names and numbers from the 1971 study (DESIGN.md section 4). None may appear in any name,
// number or text, except the F4 framing sentence. Tests scan every data file against these.

export const FORBIDDEN_NUMBERS: readonly string[] = [
  "8612", "819", "416", "5401", "1037", "2093", "4325", "5486", "7258", "3401", "5704",
];

export const FORBIDDEN_NAMES: readonly string[] = [
  "Zimbardo", "Jaffe", "Eshelman", "Korpi", "Ramsay", "Hellmann", "John Wayne",
  // Further names associated with the study, excluded as a precaution.
  "Stanford", "Maslach", "Haney", "Banks", "Prescott", "Wayne",
];

/** True if a prisoner number contains a forbidden number anywhere in its digits. */
export function isForbiddenNumber(n: string): boolean {
  return FORBIDDEN_NUMBERS.some((f) => n.includes(f));
}
