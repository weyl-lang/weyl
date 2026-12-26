
namespace ModularCheck.Data

def exchange (d : Data) : ExchangeData Val where
  n := d.d.size
  t i := d.t[i]!
  s i j := (d.s[i]!)[j]!

abbrev Fixed (d : Data) := d.exchange.Fixed
abbrev noExchange (d : Data) := d.exchange.noExchange

theorem fixed_of_noExchange {d : Data} {vs : List (Array Nat)}
    (ok : d.noExchange vs = true) : d.Fixed vs :=
  ExchangeData.fixed_of_noExchange ok

end ModularCheck.Data
