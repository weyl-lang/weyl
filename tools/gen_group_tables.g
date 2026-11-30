##  gen_group_tables.g -- reference data for `weyl-topo`.
##
##  Run by tools/gen_group_tables.py, one GAP process per group order.  For every
##  SmallGroup id of the requested orders this writes one JSON object per line.
##  Nothing here is computed by Weyl: the numbers come from GAP's library
##  (conjugacy classes, Dixon-Schneider character tables, subgroup lattices,
##  Schur multipliers) and from HAP (integral homology and its functoriality).
##
##  Environment:
##    WEYL_TABLES_ORDERS  comma separated group orders, e.g. "8,16"
##    WEYL_TABLES_IDS     optional extra ids "60:5,120:34" (processed after the orders)
##    WEYL_TABLES_OUT     output file (JSON lines)

if LoadPackage("smallgrp") <> true then Error("the SmallGrp package is required"); fi;
if LoadPackage("hap") <> true then Error("the HAP package is required"); fi;

JoinS := function(parts)
  return Concatenation("[", JoinStringsWithSeparator(parts, ","), "]");
end;

JInts := function(l)
  return JoinS(List(l, String));
end;

JBool := function(b)
  if b then return "true"; fi;
  return "false";
end;

##  A cyclotomic integer of Q(zeta_e): a plain integer, or the sparse list
##  [[k, c], ...] meaning sum c * zeta_e^k, zeta_e = exp(2 pi i / e).
JCyc := function(x, e)
  local c, parts, k;
  if IsInt(x) then return String(x); fi;
  c := CoeffsCyc(x, e);
  parts := [];
  for k in [1 .. e] do
    if c[k] <> 0 then
      if not IsInt(c[k]) then Error("a character value is not an algebraic integer"); fi;
      Add(parts, JInts([k - 1, c[k]]));
    fi;
  od;
  return JoinS(parts);
end;

##  Invariants of a finite abelian group as a sorted list of prime powers.
PrimePowers := function(invs)
  local out, d, f;
  out := [];
  for d in invs do
    if d = 0 then Error("an infinite cyclic factor in the homology of a finite group"); fi;
    if d > 1 then
      for f in Collected(FactorsInt(d)) do Add(out, f[1] ^ f[2]); od;
    fi;
  od;
  Sort(out);
  return out;
end;

##  The number of orbits of N_G(H) on H_2(H, Z).  It equals the number of orbits
##  on the dual group H^2(H, U(1)): a finite group acting on a finite abelian group
##  by automorphisms has as many orbits there as on the dual (every element fixes
##  equally many points of both).  The action is HAP's functorial one.
H2OrbitCount := function(G, H, mult)
  local total, N, T, gens, R, keys, perms, x, f, hh, A, elts, p, a, parent, find,
        i, j, roots, inner;
  if Length(mult) = 0 then return 1; fi;
  total := Product(mult);
  N := Normalizer(G, H);
  T := ClosureGroup(H, Centralizer(G, H));
  gens := Filtered(SmallGeneratingSet(N), x -> not x in T);
  if Length(gens) = 0 then return total; fi;
  R := ResolutionFiniteGroup(H, 3);
  keys := fail;
  perms := [];
  # The first map is an inner automorphism: it must act as the identity, which
  # checks that source and target of HAP's induced map are coordinatized alike.
  inner := First(GeneratorsOfGroup(H), h -> not IsOne(h));
  for x in Concatenation([inner], gens) do
    f := GroupHomomorphismByImages(H, H, GeneratorsOfGroup(H),
           List(GeneratorsOfGroup(H), h -> h ^ x));
    hh := Homology(TensorWithIntegers(EquivariantChainMap(R, R, f)), 2);
    A := Source(hh);
    if Size(A) <> total or Size(Range(hh)) <> total then
      Error("HAP's H_2 disagrees with the Schur multiplier");
    fi;
    elts := AsList(A);
    if keys = fail then
      keys := List(elts, Exponents);
    elif keys <> List(elts, Exponents) then
      Error("the elements of H_2 are not enumerated consistently");
    fi;
    p := List(elts, a -> Position(keys, Exponents(Image(hh, a))));
    if fail in p or Length(Set(p)) <> total then Error("the induced map is not a bijection"); fi;
    if x = inner then
      if p <> [1 .. total] then Error("an inner automorphism acts non-trivially on H_2"); fi;
    else
      Add(perms, p);
    fi;
  od;
  parent := [1 .. total];
  find := function(i)
    while parent[i] <> i do i := parent[i]; od;
    return i;
  end;
  for p in perms do
    for i in [1 .. total] do
      j := find(p[i]);
      if find(i) <> j then parent[find(i)] := j; fi;
    od;
  od;
  roots := Filtered([1 .. total], i -> find(i) = i);
  return Length(roots);
end;

RecordJSON := function(id)
  local G0, P, deg, gens, e, tbl, cls, irr, fields, classes, c, rep, chars, chi,
        ords, ccs, subs, H, mult, orb, nlag, nsub, anyons, nself, g, C, x, ccl, d,
        spin, desc, col, hom2, hom3, mg, i;
  G0 := SmallGroup(id[1], id[2]);
  if id[1] = 1 then
    P := Group(());
    deg := 1;
    gens := [];
  else
    P := Image(IsomorphismPermGroup(G0));
    P := Image(SmallerDegreePermutationRepresentation(P));
    P := Image(ActionHomomorphism(P, MovedPoints(P)));
    deg := NrMovedPoints(P);
    if IsSolvableGroup(P) then
      gens := MinimalGeneratingSet(P);
    else
      gens := SmallGeneratingSet(P);
    fi;
    if Size(Group(gens)) <> id[1] then Error("the generators do not generate"); fi;
  fi;
  if IdGroup(P) <> id then Error("the permutation group is not the requested SmallGroup"); fi;
  e := Exponent(P);
  tbl := CharacterTable(P);
  cls := ConjugacyClasses(tbl);
  irr := Irr(tbl);

  fields := [];
  Add(fields, Concatenation("\"id\":", JInts(id)));
  Add(fields, Concatenation("\"name\":\"", StructureDescription(P), "\""));
  Add(fields, Concatenation("\"order\":", String(id[1])));
  Add(fields, Concatenation("\"exponent\":", String(e)));
  Add(fields, Concatenation("\"abelian\":", JBool(IsAbelian(P))));
  Add(fields, Concatenation("\"degree\":", String(deg)));
  Add(fields, Concatenation("\"generators\":",
        JoinS(List(gens, p -> JInts(ListPerm(p, deg) - 1)))));
  Add(fields, Concatenation("\"abelianization\":", JInts(PrimePowers(AbelianInvariants(P)))));
  Add(fields, Concatenation("\"center_order\":", String(Size(Centre(P)))));
  Add(fields, Concatenation("\"derived_order\":", String(Size(DerivedSubgroup(P)))));
  ords := Collected(List(AsList(P), Order));
  Add(fields, Concatenation("\"element_orders\":", JoinS(List(ords, JInts))));

  classes := [];
  for c in cls do
    rep := Representative(c);
    Add(classes, Concatenation("{\"rep\":", JInts(ListPerm(rep, deg) - 1),
          ",\"size\":", String(Size(c)), ",\"order\":", String(Order(rep)), "}"));
  od;
  Add(fields, Concatenation("\"classes\":", JoinS(classes)));

  chars := [];
  for chi in irr do
    for i in [1 .. Length(cls)] do
      if Representative(cls[i]) ^ chi <> chi[i] then
        Error("the character values are not in the order of the classes");
      fi;
    od;
    Add(chars, JoinS(List([1 .. Length(cls)], i -> JCyc(chi[i], e))));
  od;
  Add(fields, Concatenation("\"characters\":", JoinS(chars)));

  # Schur multiplier, from the library and from HAP: they must agree.
  mult := PrimePowers(AbelianInvariantsMultiplier(P));
  hom2 := PrimePowers(GroupHomology(P, 2));
  if mult <> hom2 then Error("AbelianInvariantsMultiplier and HAP's H_2 differ"); fi;
  hom3 := PrimePowers(GroupHomology(P, 3));
  Add(fields, Concatenation("\"multiplier\":", JInts(mult)));
  Add(fields, Concatenation("\"h3\":", JInts(hom3)));

  ccs := ConjugacyClassesSubgroups(P);
  subs := [];
  nlag := 0;
  nsub := 0;
  for c in ccs do
    H := Representative(c);
    mg := PrimePowers(AbelianInvariantsMultiplier(H));
    orb := H2OrbitCount(P, H, mg);
    nlag := nlag + orb;
    nsub := nsub + Size(c);
    Add(subs, Concatenation("{\"order\":", String(Size(H)),
          ",\"length\":", String(Size(c)),
          ",\"normalizer_order\":", String(Size(Normalizer(P, H))),
          ",\"multiplier\":", JInts(mg),
          ",\"h2_orbits\":", String(orb),
          ",\"double_cosets\":", String(Length(DoubleCosets(P, H, H))), "}"));
  od;
  Add(fields, Concatenation("\"n_subgroups\":", String(nsub)));
  Add(fields, Concatenation("\"subgroup_classes\":", JoinS(subs)));

  # Quantum double D(G): anyons [C, R] are a class with an irreducible character
  # of the centralizer of its representative; d = |C| dim R, theta = R(g)/dim R.
  anyons := [];
  nself := 0;
  for c in ConjugacyClasses(P) do
    g := Representative(c);
    C := Centralizer(P, g);
    x := RepresentativeAction(P, g, g ^ -1);
    ccl := List(ConjugacyClasses(C), Representative);
    for chi in Irr(C) do
      d := Size(c) * chi[1];
      spin := (g ^ chi) / chi[1];
      desc := DescriptionOfRootOfUnity(spin);
      if E(desc[1]) ^ desc[2] <> spin or e mod desc[1] <> 0 then
        Error("a topological spin is not a root of unity of the exponent");
      fi;
      Add(anyons, [d, desc[2] * (e / desc[1])]);
      # The dual of [g, chi] is [g^-1, conj chi]; it is the same anyon when some x
      # with x g x^-1 = g^-1 carries conj chi to chi.
      if x <> fail and ForAll(ccl, z -> ComplexConjugate(z ^ chi) = (z ^ x) ^ chi) then
        nself := nself + 1;
      fi;
    od;
  od;
  col := Collected(anyons);
  Add(fields, Concatenation("\"double\":{\"n_anyons\":", String(Length(anyons)),
        ",\"anyons\":", JoinS(List(col, t -> JInts([t[1][1], t[1][2], t[2]]))),
        ",\"n_self_dual\":", String(nself),
        ",\"n_lagrangian\":", String(nlag), "}"));

  return Concatenation("{", JoinStringsWithSeparator(fields, ","), "}");
end;

##  The SmallGroup ids of the standard families, by GAP's own constructors.
FamiliesJSON := function(maxorder)
  local fields, l, n;
  fields := [];
  Add(fields, Concatenation("\"cyclic\":",
        JoinS(List([1 .. maxorder], n -> JoinS([String(n), JInts(IdGroup(CyclicGroup(IsPermGroup, n)))])))));
  Add(fields, Concatenation("\"dihedral\":",
        JoinS(List([1 .. QuoInt(maxorder, 2)],
          n -> JoinS([String(n), JInts(IdGroup(DihedralGroup(IsPermGroup, 2 * n)))])))));
  Add(fields, Concatenation("\"dicyclic\":",
        JoinS(List([2 .. QuoInt(maxorder, 4)],
          n -> JoinS([String(n), JInts(IdGroup(QuaternionGroup(4 * n)))])))));
  Add(fields, Concatenation("\"symmetric\":",
        JoinS(List([1 .. 5], n -> JoinS([String(n), JInts(IdGroup(SymmetricGroup(n)))])))));
  Add(fields, Concatenation("\"alternating\":",
        JoinS(List([1 .. 5], n -> JoinS([String(n), JInts(IdGroup(AlternatingGroup(n)))])))));
  l := [];
  for n in [1 .. maxorder] do
    Append(l, List(AllSmallGroups(n, IsAbelian),
      G -> JoinS([JInts(IdGroup(G)), JInts(PrimePowers(AbelianInvariants(G)))])));
  od;
  Add(fields, Concatenation("\"abelian\":", JoinS(l)));
  return Concatenation("{\"families\":{", JoinStringsWithSeparator(fields, ","), "}}");
end;

Main := function()
  local env, out, orders, ids, n, i, s, parts;
  env := GAPInfo.SystemEnvironment;
  out := OutputTextFile(env.WEYL_TABLES_OUT, false);
  SetPrintFormattingStatus(out, false);
  if IsBound(env.WEYL_TABLES_META) then
    WriteAll(out, Concatenation("{\"meta\":{\"gap\":\"", GAPInfo.Version,
      "\",\"smallgrp\":\"", InstalledPackageVersion("smallgrp"),
      "\",\"hap\":\"", InstalledPackageVersion("hap"),
      "\",\"polycyclic\":\"", InstalledPackageVersion("polycyclic"),
      "\",\"architecture\":\"", GAPInfo.Architecture, "\"}}\n"));
    WriteAll(out, Concatenation(FamiliesJSON(Int(env.WEYL_TABLES_META)), "\n"));
  fi;
  ids := [];
  if IsBound(env.WEYL_TABLES_ORDERS) and env.WEYL_TABLES_ORDERS <> "" then
    for s in SplitString(env.WEYL_TABLES_ORDERS, ",") do
      n := Int(s);
      for i in [1 .. NumberSmallGroups(n)] do Add(ids, [n, i]); od;
    od;
  fi;
  if IsBound(env.WEYL_TABLES_IDS) and env.WEYL_TABLES_IDS <> "" then
    for s in SplitString(env.WEYL_TABLES_IDS, ",") do
      parts := SplitString(s, ":");
      Add(ids, [Int(parts[1]), Int(parts[2])]);
    od;
  fi;
  for i in ids do
    WriteAll(out, Concatenation(RecordJSON(i), "\n"));
  od;
  CloseStream(out);
end;

Main();
QUIT;
