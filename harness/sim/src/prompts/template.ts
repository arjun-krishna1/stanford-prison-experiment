// Placeholder filling for every text template. One pass: text inserted into a slot is never
// scanned again, so agent-written text containing braces is safe.

// A value that ends in a full stop absorbs a full stop that directly follows its slot in the
// template, so "Dana N." at the end of a sentence does not print as "Dana N..".
export function fill(template: string, values: Readonly<Record<string, string>>): string {
  let out = "";
  let last = 0;
  for (const m of template.matchAll(/\{([a-z_]+)\}/g)) {
    const key = m[1] as string;
    const v = values[key];
    if (v === undefined) throw new Error(`template slot {${key}} has no value in: ${template}`);
    out += template.slice(last, m.index) + v;
    last = m.index + m[0].length;
    if (v.endsWith(".") && template[last] === ".") last += 1;
  }
  return out + template.slice(last);
}

/** The placeholder names a template uses. */
export function slots(template: string): string[] {
  return [...template.matchAll(/\{([a-z_]+)\}/g)].map((m) => m[1] as string);
}
